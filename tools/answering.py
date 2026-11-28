"""Intent-guided retrieval: several routes to the records an answer is about, reconciled by code, with what each route
found, what only one route found and whether the answer may claim to be complete (docs/answering.md, "Retrieval and
reconciliation").

A *route* is a query plan (its records are the ones a ``key`` variable binds, or a grouped plan's keys) or an evidence
search (its records are those the hits cite, and the other records citing the same quote, of a ``label``). Routes run on
one loaded document; ``combine`` unites, intersects or subtracts their records (an expression of route names), so no
model copies or compares lists of ids. Each record keeps the routes that found it and the evidence its rows cite.

What reconciliation never does: merge two records because their names, formulas or quotes look alike; average or pick
between conflicting values (they stay with their own rows); turn an empty or partial result into an absence. The
``completeness`` block says whether the answer may be read as exhaustive for the routes run, and why not: a route that
was truncated by its limit, could not decide a comparison or an absence, was a search (which ranks and stops at k), or
returned a status other than answered or no_matching_record. ``absence`` wording follows from it: "none recorded" only
when exhaustive, "not found by these routes" otherwise.

The answer *intent* (answer kind, grain, completeness obligation) is checked against the routes: an absence or an
exhaustive list needs at least two routes, one of them a structured plan; a count of records is counted by records.

Patterns (:data:`PATTERNS`) are a small library of parameterized plans compiled to ordinary query plans, inspectable and
editable before they run."""

from __future__ import annotations

import copy
from typing import Any, Callable

from . import pgraph_query
from .util import ScaleError

ANSWER_KINDS = ("lookup", "list", "count", "ranking", "comparison", "path", "explanation", "absence")
GRAINS = ("record", "result_entry", "source", "independent_work", "ordered_pair", "unordered_pair", "group")
COMPLETENESS = ("exact_lookup", "exhaustive", "discovery")
LISTED = 500


def check_intent(intent: Any) -> dict:
    """An answer intent's shape: answer_kind, grain and completeness from their vocabularies, entities and requirements
    lists. Returned normalized; an error names what is expected."""
    if intent is None:
        return {}
    if not isinstance(intent, dict):
        raise ScaleError("intent is an object: {answer_kind, grain, completeness, entities, requirements}")
    for k, allowed in (("answer_kind", ANSWER_KINDS), ("grain", GRAINS), ("completeness", COMPLETENESS)):
        if intent.get(k) is not None and intent[k] not in allowed:
            raise ScaleError(f"intent.{k} is one of {', '.join(allowed)}, not {intent[k]!r}")
    for k in ("entities", "requirements"):
        if intent.get(k) is not None and not isinstance(intent[k], list):
            raise ScaleError(f"intent.{k} is a list")
    return dict(intent)


def _check_routes(routes: Any) -> list[dict]:
    if not isinstance(routes, list) or not routes:
        raise ScaleError("routes is a non-empty list of {name, plan, key} or {name, search: {query, k}, label}")
    names = set()
    for r in routes:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not r["name"].strip():
            raise ScaleError(f"each route has a name: {r!r}")
        if r["name"] in names:
            raise ScaleError(f"two routes are named {r['name']!r}")
        names.add(r["name"])
        if ("plan" in r) == ("search" in r):
            raise ScaleError(f"the route {r['name']} is a plan (plan, key) or a search (search, label), one of them")
        if "plan" in r and not isinstance(r.get("key"), str):
            raise ScaleError(f"the route {r['name']} names in key the plan variable whose records it finds")
        if "plan" in r:
            plan = r["plan"] if isinstance(r["plan"], dict) else {}
            declared = {(plan.get("match") or {}).get("as", "self")} | {st.get("as") for st in plan.get("steps") or []
                                                                         if isinstance(st, dict) and st.get("as")}
            if r["key"] not in declared:
                raise ScaleError(f"the route {r['name']}: key {r['key']!r} is not a variable its plan binds outside a "
                                 f"pattern ({', '.join(sorted(map(str, declared)))})")
        if "search" in r and not (isinstance(r["search"], dict) and isinstance(r["search"].get("query"), str)
                                  and isinstance(r.get("label"), str)):
            raise ScaleError(f"the route {r['name']} searches {{query, k}} for records of a label (label)")
    return routes


def _evaluate(expr: Any, found: dict[str, set], names: list[str]) -> set:
    """``combine``: a route name, or {union | intersection: [expr, ...]}, {difference: [a, b]}."""
    if expr is None:
        return set().union(*found.values())
    if isinstance(expr, str):
        if expr not in found:
            raise ScaleError(f"combine names {expr!r}, which is not a route ({', '.join(names)})")
        return set(found[expr])
    if isinstance(expr, dict) and len(expr) == 1:
        op, args = next(iter(expr.items()))
        if op in ("union", "intersection") and isinstance(args, list) and args:
            sets = [_evaluate(a, found, names) for a in args]
            return set().union(*sets) if op == "union" else set.intersection(*sets)
        if op == "difference" and isinstance(args, list) and len(args) == 2:
            return _evaluate(args[0], found, names) - _evaluate(args[1], found, names)
    raise ScaleError("combine is a route name, or {union: [...]}, {intersection: [...]}, {difference: [a, b]}")


def retrieve(doc: dict, spec: dict, routes: list[dict], combine: Any = None, intent: Any = None,
             search: Callable[..., dict] | None = None, evidence_index=None, graph=None) -> dict:
    """Run ``routes`` on ``doc`` and reconcile their records (module docstring). ``search(query, k, mode,
    published_before)`` returns a search result (``scale_search``'s); ``evidence_index`` serves plans with text."""
    intent = check_intent(intent)
    routes = _check_routes(routes)
    g = graph if graph is not None else pgraph_query.Graph(doc, spec)
    nodes = g.nodes
    found: dict[str, set] = {}
    evidence: dict[str, dict[str, list]] = {}           # record -> route -> [(source, locator)]
    reports, access = [], []
    for r in routes:
        rep: dict[str, Any] = {"name": r["name"], "kind": "plan" if "plan" in r else "search"}
        ids: set = set()
        if "plan" in r:
            plan = copy.deepcopy(r["plan"])
            res = pgraph_query.run(doc, spec, plan, evidence_index if plan.get("text") else None, g)
            access.append(res.get("access"))
            key = r["key"]
            if res.get("result_kind") == "groups":
                if key not in (plan.get("group_by") or []):
                    raise ScaleError(f"the route {r['name']} groups by {plan.get('group_by')}: its key must be one of them")
                ids = {gr["key"][key] for gr in res.get("groups") or [] if isinstance(gr["key"].get(key), str)}
                for gr in res.get("groups") or []:
                    if isinstance(gr["key"].get(key), str):
                        evidence.setdefault(gr["key"][key], {}).setdefault(r["name"], [])
            else:
                for row in res.get("rows") or []:
                    rid = (row.get("bound") or {}).get(key)
                    if key not in (row.get("bound") or {}):
                        raise ScaleError(f"the route {r['name']}: key {key!r} is not a variable of its plan")
                    if isinstance(rid, str):
                        ids.add(rid)
                        cites = evidence.setdefault(rid, {}).setdefault(r["name"], [])
                        for ev in row.get("evidence") or []:
                            pair = [ev.get("source"), ev.get("locator")]
                            if ev.get("source") and pair not in cites and len(cites) < 12:
                                cites.append(pair)
            cov = res.get("coverage") or {}
            rep.update(status=res["status"], returned=res.get("returned"),
                       undecided=sum(s.get("absence_undecided", 0) + s.get("rows_not_evaluated", 0)
                                     for s in cov.get("steps") or []),
                       left_out=(cov.get("excluded") or {}).get("total", 0))
            if res["status"] == "schema_gap":
                rep["schema_gaps"] = res.get("schema_gaps")
        else:
            if search is None:
                raise ScaleError(f"the route {r['name']} is a search, and no evidence index is available here")
            q = r["search"]
            k = int(q.get("k", 50))
            hits = search(q["query"], k, q.get("mode", "hybrid"), q.get("published_before"))
            access.append(hits.get("access"))
            label = r["label"]
            if label not in (spec.get("nodes") or {}):
                raise ScaleError(f"the route {r['name']} searches for records of {label!r}, which is not a declared label")
            for h in hits.get("hits") or []:
                for rec in [h.get("record")] + [a.get("record") for a in h.get("also") or []]:
                    cands = [rec] if rec in nodes else []
                    lk = g.links.get(rec)
                    if lk:
                        cands = [lk["source"], lk["target"]]
                    for c in cands:
                        if c in nodes and g.is_a(c, label):
                            ids.add(c)
                            cites = evidence.setdefault(c, {}).setdefault(r["name"], [])
                            pair = [h.get("source"), h.get("locator")]
                            if h.get("source") and pair not in cites and len(cites) < 12:
                                cites.append(pair)
            rep.update(status="answered" if ids else "no_matching_record", hits=len(hits.get("hits") or []), k=k,
                       saturated=len(hits.get("hits") or []) >= k)
        rep["found"] = len(ids)
        found[r["name"]] = ids
        reports.append(rep)
    names = [r["name"] for r in routes]
    chosen = _evaluate(combine, found, names)
    records = []
    for rid in sorted(chosen):
        n = nodes.get(rid) or {}
        by = [nm for nm in names if rid in found[nm]]
        records.append({"id": rid, "label": n.get("label"), "name": (n.get("props") or {}).get("name"), "found_by": by,
                        "evidence": {nm: evidence.get(rid, {}).get(nm, []) for nm in by if evidence.get(rid, {}).get(nm)}})
    only = {nm: sorted(i for i in found[nm] & chosen if all(i not in found[o] for o in names if o != nm))
            for nm in names} if len(names) > 1 else {}
    why_not = []
    for rep in reports:
        ret = rep.get("returned") or {}
        if ret and ret.get("matched", 0) > ret.get("returned", 0):
            why_not.append(f"{rep['name']}: its limit kept {ret['returned']} of {ret['matched']} {ret.get('kind')}")
        if rep.get("undecided"):
            why_not.append(f"{rep['name']}: {rep['undecided']} rows could not be decided (a value missing or not comparable)")
        if rep.get("status") not in ("answered", "no_matching_record", None):
            why_not.append(f"{rep['name']}: status {rep['status']}")
        if rep["kind"] == "search" and rep.get("saturated"):
            why_not.append(f"{rep['name']}: the search returned its k={rep['k']} hits; more may rank below")
    plans = [r for r in reports if r["kind"] == "plan"]
    if len(reports) < 2:
        why_not.append("one route only: a second route (another plan, or an evidence search) checks recall")
    if not plans:
        why_not.append("no structured plan: a search finds records by their quotes and ranks them; it never shows that "
                       "a record is absent")
    if any(only.get(nm) for nm in names) and len(names) > 1:
        lone = {nm: len(v) for nm, v in only.items() if v}
        why_not.append("records found by one route only (" + ", ".join(f"{k} {v}" for k, v in lone.items())
                       + "): read them before deciding the answer")
    exhaustive = not why_not
    completeness = {"exhaustive_for_these_routes": exhaustive, "why_not": why_not,
                    "absence_wording": ("none recorded in this graph" if exhaustive else
                                        "not found by these routes (not shown absent)")}
    checks = _check_intent_against(intent, routes, reports, records, nodes) if intent else []
    levels = [a.get("level") for a in access if isinstance(a, dict) and a.get("level")]
    order = ["public", "project", "institution", "private"]
    least = max(levels, key=lambda x: order.index(x) if x in order else len(order)) if levels else None
    return {"intent": intent or None, "routes": reports, "combine": combine, "count": len(records),
            "records": records[:LISTED], **({"records_listed": LISTED} if len(records) > LISTED else {}),
            "only_found_by": {k: v for k, v in only.items() if v}, "completeness": completeness, "intent_checks": checks,
            "access": {"level": least, "note": "the least open of the routes' answers"} if least else None,
            "limitations": ["Records are reconciled by id only: two records with similar names are two records; values "
                            "stay with the rows that report them.",
                            "An absence in this graph is not an absence in the literature."]}


def _check_intent_against(intent: dict, routes: list[dict], reports: list[dict], records: list[dict], nodes: dict) -> list[str]:
    """What the routes leave unmet of the intent (shown, never enforced: the model or the reader decides)."""
    out = []
    kinds = {r["kind"] for r in reports}
    if intent.get("answer_kind") == "absence" or intent.get("completeness") == "exhaustive":
        if len(reports) < 2 or "plan" not in kinds:
            out.append("an absence or an exhaustive answer needs at least two routes, one of them a structured plan")
    grain = intent.get("grain")
    labels = {r["label"] for r in records}
    if grain == "source" and labels and labels != {"Source"}:
        out.append(f"the grain is source, but the records found are {', '.join(sorted(map(str, labels)))}: key the routes "
                   "on the source variable")
    if grain == "independent_work":
        out.append("independent works are not sources: say which sources report the same work (sibling patents, one "
                   "group's papers), or count sources and say so")
    for ent in intent.get("entities") or []:
        if isinstance(ent, dict) and ent.get("selected") and ent["selected"] not in nodes:
            out.append(f"the entity {ent.get('mention')!r} is grounded to {ent['selected']}, which the graph does not have")
    return out


# ------------------------------------------------------------------------------------------ patterns
def _p(name: str, params: dict, doc: str, build: Callable[..., dict]) -> dict:
    return {"name": name, "params": params, "description": doc, "build": build}


def _species_filter(var: str, ids: list[str]) -> dict:
    return {"from": var, "edge": "HAS_COMPONENT", "to": "ChemicalSpecies", "as": f"{var}_x",
            "where": [{"prop": "id", "op": "in", "value": ids}]}


def _tests_with(params):
    steps = [{"from": "test", "edge": "USES_CATALYST", "to": "CatalystSample", "as": "sample"},
             {"from": "sample", "edge": "HAS_FORMULATION", "to": "Catalyst", "as": "catalyst"}]
    plan_steps = [{"from": "test", "exists": steps + [_species_filter("catalyst", [x])]} for x in params.get("all_of") or []]
    if params.get("any_of"):
        plan_steps.append({"from": "test", "exists": steps + [_species_filter("catalyst", params["any_of"])]})
    if params.get("none_of"):
        plan_steps.append({"from": "test", "absent": steps + [_species_filter("catalyst", params["none_of"])]})
    return {"match": {"label": "CatalyticTest", "as": "test"}, "steps": plan_steps or steps,
            "return": ["test.name"], "evidence": True, "limit": 2000}


def _distinct_count(params):
    return {"match": {"label": params["label"], "as": "x"},
            "steps": [{"from": "x", "edge": params["edge"], "direction": params.get("direction", "out"),
                       **({"to": params["of"]} if params.get("of") else {}), "as": "y"}],
            "group_by": ["y" if params.get("by") == "target" else "x"],
            "aggregate": [{"fn": "count_distinct", "var": "x" if params.get("by") == "target" else "y", "as": "n"}],
            "order_by": [{"prop": "n", "desc": True}], "limit": int(params.get("limit", 2000))}


def _reachable(params):
    return {"match": {"id": params["start"], "as": "start"},
            "steps": [{"from": "start", "edge": params["edge"], "direction": params.get("direction", "out"),
                       "hops": {"min": int(params.get("min", 1)), "max": int(params.get("max", 32))},
                       **({"to": params["to"]} if params.get("to") else {}), "as": "reached"}],
            "return": ["reached.name"], "limit": 2000}


def _on_loop(params):
    return {"match": {"label": params.get("label", "Instrument"), "as": "unit"},
            "steps": [{"from": "unit", "edge": params.get("edge", "FEEDS_INTO"), "hops": {"min": 1, "max": int(params.get("max", 64))},
                       "as": "unit"}], "return": ["unit.name"], "limit": 2000}


def _without(params):
    return {"match": {"label": params["label"], "as": "x"},
            "steps": [{"from": "x", "absent": [{"edge": params["edge"], "direction": params.get("direction", "out"),
                                               **({"to": params["to"]} if params.get("to") else {}), "as": "y"}]}],
            "return": ["x.name"], "limit": 2000}


def _claims_about(params):
    return {"match": {"label": "Claim", "as": "claim"},
            "steps": [{"from": "claim", "edge": "ABOUT", "as": "about", "where": [{"prop": "id", "op": "in", "value": params["about"]}]},
                      {"from": "claim", "edge": ["SUPPORTS", "CONTRADICTS"], "direction": "in", "as": "by", "edge_as": "link",
                       "optional": True}],
            "return": ["claim.statement", "claim.claim_status", "link.type", "by.name"], "evidence": True, "limit": 2000}


PATTERNS = {p["name"]: p for p in [
    _p("tests_with_components", {"all_of": "species ids every test's catalyst must contain", "any_of": "species ids, one of "
       "them", "none_of": "species ids no catalyst of the test may contain"},
       "Catalytic tests by the components of their catalysts (a test counts when one of its catalysts has the component; "
       "none_of holds over every catalyst of the test).", _tests_with),
    _p("distinct_count", {"label": "the records counted from", "edge": "the link type", "direction": "out|in|both",
                          "of": "the label at the other end (optional)", "by": "source (default) or target: whose "
                          "records are the groups", "limit": "groups kept"},
       "Distinct records at the other end of a link, per record (or per target with by: target), largest first.",
       _distinct_count),
    _p("reachable", {"start": "a record id", "edge": "the link type", "direction": "out|in|both", "min": "links, default 1",
                     "max": "links, default 32", "to": "label reached (optional)"},
       "Records reached from one record along a chain of links of any length (walks: a record also reached directly "
       "counts when a longer walk reaches it).", _reachable),
    _p("on_loop", {"label": "default Instrument (process units and reactors)", "edge": "default FEEDS_INTO", "max": "links"},
       "Records that reach themselves again along a link type (a recycle loop).", _on_loop),
    _p("without", {"label": "records kept", "edge": "the link type they must not have", "direction": "out|in|both",
                   "to": "label at the other end (optional)"},
       "Records with no link of a type (an absence decided only when it can be).", _without),
    _p("claims_about", {"about": "record ids the claims are ABOUT"},
       "Claims about given records with their status and the experiments or claims that support or contradict them.",
       _claims_about),
]}


def pattern(name: str | None = None, params: dict | None = None) -> dict:
    """The pattern library (no name), or one pattern compiled to a query plan with ``params``."""
    if name is None:
        return {"patterns": [{k: p[k] for k in ("name", "params", "description")} for p in PATTERNS.values()]}
    if name not in PATTERNS:
        raise ScaleError(f"no pattern {name!r}; patterns: {', '.join(PATTERNS)}")
    try:
        plan = PATTERNS[name]["build"](params or {})
    except KeyError as e:
        raise ScaleError(f"the pattern {name} needs {e.args[0]} ({PATTERNS[name]['params'].get(e.args[0], '')})") from None
    return {"pattern": name, "params": params or {}, "plan": plan,
            "note": "an ordinary query plan: read it, change it, then run it with scale_query (or as a route of scale_retrieve)"}
