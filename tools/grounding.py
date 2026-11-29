"""Grounding names to records and schema concepts, and diagnosing a query plan before its answer is read.

``ground`` turns a mention ("zinc oxide", "Cr2O3", "M. R. Fenske", "chromium in any form", "poisoned by", "promoter")
into candidates, each with the rule that matched it and what it is linked to, and says when several are equally good:
it proposes, the model or the reader chooses. No alias ever decides an identity: "copper oxide" finds CuO and Cu2O as
two candidates, and CO (carbon monoxide) never matches Co (cobalt), as filters and search read formulas.

``explain`` reads a plan against the document and its schema and returns diagnostics with suggested repairs (a label
the graph never links that way and the labels it does, a reversed direction, a typo, a unit not in use and the units
that are, a vocabulary value the schema does not hold, an id the graph does not have) and the rows each stage kept. It
never changes the plan: weakening a question until rows appear is a decision, not a repair.

Both are deterministic and read only the document and the schema it pins (docs/querying.md, "Grounding and plan
diagnostics")."""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from typing import Any

from . import pgraph_query
from .passages import FORMULAS, SPELLING, is_formula
from .util import ScaleError

# element names a mention may use for a symbol (case-insensitive names, case-sensitive symbols)
ELEMENT_NAMES = {"H": "hydrogen", "B": "boron", "C": "carbon", "N": "nitrogen", "O": "oxygen", "F": "fluorine",
                 "Na": "sodium", "Mg": "magnesium", "Al": "aluminum", "Si": "silicon", "P": "phosphorus", "S": "sulfur",
                 "Cl": "chlorine", "K": "potassium", "Ca": "calcium", "Ti": "titanium", "V": "vanadium",
                 "Cr": "chromium", "Mn": "manganese", "Fe": "iron", "Co": "cobalt", "Ni": "nickel", "Cu": "copper",
                 "Zn": "zinc", "Ga": "gallium", "Ge": "germanium", "As": "arsenic", "Se": "selenium", "Br": "bromine",
                 "Zr": "zirconium", "Mo": "molybdenum", "Ru": "ruthenium", "Rh": "rhodium", "Pd": "palladium",
                 "Ag": "silver", "Cd": "cadmium", "In": "indium", "Sn": "tin", "Sb": "antimony", "I": "iodine",
                 "Ba": "barium", "La": "lanthanum", "Ce": "cerium", "W": "tungsten", "Re": "rhenium", "Ir": "iridium",
                 "Pt": "platinum", "Au": "gold", "Hg": "mercury", "Pb": "lead", "Bi": "bismuth", "Th": "thorium",
                 "U": "uranium", "Be": "beryllium", "Li": "lithium"}
ELEMENT_STEMS = {"S": ("sulf", "sulph", "thio", "mercaptan"), "Cr": ("chrom",), "Cu": ("copper", "cupr"),
                 "Zn": ("zinc",), "Fe": ("iron", "ferr"), "Mn": ("mangan",), "Al": ("alumin",), "Ni": ("nickel",),
                 "Co": ("cobalt",), "Th": ("thori",), "Mg": ("magnes",)}
# plain words for schema concepts the names of labels and edges do not say (a curated table, read case-insensitively)
SCHEMA_WORDS = {"poison": ["INHIBITED_BY"], "poisoned": ["INHIBITED_BY"], "poisoning": ["INHIBITED_BY"],
                "inhibit": ["INHIBITED_BY"], "deactivated": ["INHIBITED_BY"], "control": ["CONTROL_FOR"],
                "fed": ["FED_WITH", "HAS_INPUT"], "feed": ["FED_WITH", "Feed"], "contains": ["HAS_COMPONENT"],
                "component": ["HAS_COMPONENT"], "promoter": ["HAS_COMPONENT.role"], "support": ["HAS_COMPONENT.role"],
                "author": ["AUTHORED_BY"], "co-author": ["AUTHORED_BY"], "coauthor": ["AUTHORED_BY"],
                "paper": ["Source"], "patent": ["Source"], "article": ["Source"], "publication": ["Source"],
                "test": ["CatalyticTest"], "run": ["CatalyticTest"], "experiment": ["Experiment"],
                "downstream": ["FEEDS_INTO"], "upstream": ["FEEDS_INTO"], "recycle": ["FEEDS_INTO"],
                "after": ["PRECEDES"], "before": ["PRECEDES"], "precedes": ["PRECEDES"], "claim": ["Claim"],
                "finding": ["Claim"], "hypothesis": ["Hypothesis"], "mechanism": ["Mechanism"],
                "compared": ["COMPARED_WITH"], "competes": ["COMPETES_WITH"], "prepared": ["PREPARED_BY"],
                "precursor": ["PREPARED_FROM", "HAS_COMPONENT.role"], "reactor": ["Reactor", "IN_REACTOR"],
                "unit": ["ProcessUnit"], "equipment": ["Instrument"], "sample": ["CatalystSample"],
                "catalyst": ["Catalyst"], "species": ["ChemicalSpecies"], "compound": ["ChemicalSpecies"]}
RULES = ("id", "formula", "name", "alias", "words", "element")        # strongest first
WORD = re.compile(r"[\w\-·()]+", re.U)
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")      # Cu₂O is Cu2O


def _norm(text: str) -> str:
    words = [SPELLING.get(w, w) for w in re.findall(r"[a-zà-öø-ÿ0-9]+", (text or "").lower())]
    return " ".join(words)


def _camel_words(name: str) -> str:
    return " ".join(re.findall(r"[A-Z][a-z]+|[A-Z]+(?![a-z])", name)).lower() if not name.isupper() \
        else name.replace("_", " ").lower()


def symbols(formula: str) -> set[str]:
    """The element symbols a formula holds, as printed (case meaningful): Cr2O3 -> {Cr, O}; (NH4)2CrO4 -> {N, H, Cr, O}."""
    return set(re.findall(r"[A-Z][a-z]?", formula or ""))


def element_of(mention: str) -> str | None:
    """The element a mention names (a symbol as printed, or a name), or None."""
    m = mention.strip()
    if m in ELEMENT_NAMES:
        return m
    low = _norm(m)
    for sym, name in ELEMENT_NAMES.items():
        if low in (name, name + "s") or any(low.startswith(st) for st in ELEMENT_STEMS.get(sym, ())) and len(low.split()) == 1:
            return sym
    return None


class Index:
    """What grounding reads of one document: records by label, link counts per record and type, and the link patterns
    (source label, edge type, target label) with their counts."""

    def __init__(self, doc: dict, spec: dict):
        self.doc, self.spec = doc, spec
        self.nodes = {n["id"]: n for n in doc.get("nodes") or [] if isinstance(n, dict) and n.get("id")}
        self.degree: Counter = Counter()
        self.links_of: dict[str, Counter] = defaultdict(Counter)
        self.patterns: Counter = Counter()
        for lk in doc.get("links") or []:
            s, t, ty = lk.get("source"), lk.get("target"), lk.get("type")
            if s in self.nodes and t in self.nodes:
                self.degree[s] += 1
                self.degree[t] += 1
                self.links_of[s][f"{ty} →"] += 1
                self.links_of[t][f"← {ty}"] += 1
                self.patterns[(self.nodes[s]["label"], ty, self.nodes[t]["label"])] += 1
        self.labels = Counter(n["label"] for n in self.nodes.values())

    def descendants(self, label: str) -> set[str]:
        """A label and every label that is_a it."""
        return {lab for lab, d in (self.spec.get("nodes") or {}).items()
                if lab == label or label in (d.get("ancestors") or [])}

    def ancestors(self, label: str) -> list[str]:
        return list(((self.spec.get("nodes") or {}).get(label) or {}).get("ancestors") or [])

    def common_ancestor(self, labels: set[str]) -> str | None:
        """The nearest label that every one of ``labels`` is (itself included), or None."""
        chains = [[lab] + self.ancestors(lab) for lab in labels]
        if not chains:
            return None
        for cand in chains[0]:
            if all(cand in c for c in chains[1:]):
                return cand
        return None


def _candidate(ix: Index, nid: str, rule: str, field: str, matched: str) -> dict:
    n = ix.nodes[nid]
    p = n.get("props") or {}
    return {"id": nid, "label": n["label"], "name": p.get("name") or p.get("title"),
            **({"formula": p["formula"]} if p.get("formula") else {}), "rule": rule, "field": field, "matched": matched,
            "links": ix.degree[nid], "link_types": dict(ix.links_of[nid].most_common(6))}


def ground(doc: dict, spec: dict, mention: str, label: str | None = None, element: bool = False, limit: int = 20,
           index: Index | None = None) -> dict:
    """Candidates for ``mention``: records (rule: id, formula as printed, name, alias, words, or element with
    ``element``: any record whose formula holds the element, or whose name names it) of ``label`` and the labels that
    are it when given, strongest rule first, then the most linked; and the schema concepts the mention's words name
    (labels, edge types, vocabulary values), each with how often the document uses it. ``ambiguous`` says that more
    than one record matched by the strongest rule that matched: choose, or ask."""
    if not isinstance(mention, str) or not mention.strip():
        raise ScaleError("ground: give the words to ground (a name, a formula, an id)")
    ix = index or Index(doc, spec)
    mention = mention.translate(SUBSCRIPTS)
    if label is not None and label not in (spec.get("nodes") or {}):
        raise ScaleError(f"ground: label {label!r} is not declared; labels: {', '.join(sorted(ix.labels))}")
    allowed = ix.descendants(label) if label else None
    m = mention.strip()
    low = _norm(m)
    alias_formulas = {f for f, name in FORMULAS.items() if name == low}            # "zinc oxide" -> ZnO
    sym = element_of(m) if element else None
    if element and sym is None:
        raise ScaleError(f"ground: {mention!r} names no element (a symbol such as Cr, or a name such as chromium)")
    found: dict[str, dict] = {}

    def add(nid: str, rule: str, field: str, matched: str) -> None:
        if allowed is not None and ix.nodes[nid]["label"] not in allowed:
            return
        if nid not in found or RULES.index(rule) < RULES.index(found[nid]["rule"]):
            found[nid] = _candidate(ix, nid, rule, field, matched)

    words = set(low.split())
    for nid, n in ix.nodes.items():
        p = n.get("props") or {}
        name = p.get("name") or p.get("title") or ""
        f = p.get("formula").translate(SUBSCRIPTS) if isinstance(p.get("formula"), str) else ""
        if nid == m:
            add(nid, "id", "id", nid)
            continue
        if f and (f == m or (is_formula(m) is False and f in alias_formulas)):
            add(nid, "formula" if f == m else "alias", "formula", f)
        if isinstance(name, str) and name:
            nn = _norm(name)
            if (name.strip() == m) if is_formula(m) else (nn == low):     # a formula's case is meaningful in a name too
                add(nid, "name", "name", name)
            elif words and words <= set(nn.split()) and not is_formula(m):
                add(nid, "words", "name", name)
        if sym and ((f and sym in symbols(f)) or any(st in _norm(name) for st in
                                                       ELEMENT_STEMS.get(sym, (ELEMENT_NAMES.get(sym, "~"),)))):
            add(nid, "element", "formula" if f and sym in symbols(f) else "name", f or name)
    ranked = sorted(found.values(), key=lambda c: (RULES.index(c["rule"]), -c["links"], c["id"]))
    best = ranked[0]["rule"] if ranked else None
    tied = [c for c in ranked if c["rule"] == best]
    out = {"mention": mention, **({"label": label} if label else {}), **({"element": sym} if sym else {}),
           "candidates": ranked[:limit], "total": len(ranked),
           "ambiguous": len(tied) > 1 and best != "element",
           "schema": schema_matches(ix, mention)}
    if out["ambiguous"]:
        out["note"] = (f"{len(tied)} records match by {best}: they are different records (choose by their links and "
                       "label, or ask); never merge them")
    if len(ranked) > limit:
        out["note_limit"] = f"{len(ranked)} candidates; the first {limit} are listed (raise limit, or narrow by label)"
    if not ranked:
        out["note"] = ("no record matches; try another spelling, a formula, element: true for an element in any compound, "
                       "or scale graph search for the words the sources use")
    return out


def schema_matches(ix: Index, mention: str) -> list[dict]:
    """The labels, edge types and vocabulary values a mention's words name (by their names, or SCHEMA_WORDS), each
    with how often the document uses it: what a plan would match, follow or filter on."""
    spec = ix.spec
    words = set(_norm(mention).split()) | {w.rstrip("s") for w in _norm(mention).split()}
    out: dict[str, dict] = {}
    for lab in spec.get("nodes") or {}:
        lw = set(_camel_words(lab).split())
        if lw and lw <= words:
            subs = sorted(ix.descendants(lab) - {lab})
            out[lab] = {"kind": "label", "name": lab, "records": sum(ix.labels[x] for x in ix.descendants(lab)),
                        **({"includes": subs} if subs else {}), **({"is_a": ix.ancestors(lab)} if ix.ancestors(lab) else {})}
    for e in spec.get("edges") or {}:
        ew = set(e.lower().split("_")) - {"by", "with", "for", "of", "has", "in", "to", "as", "from"}
        if ew and ew <= words:
            out[e] = {"kind": "edge", "name": e, "links": sum(n for (_, t, _), n in ix.patterns.items() if t == e)}
    for w in words:
        for target in SCHEMA_WORDS.get(w, []):
            if target in out:
                continue
            if "." in target:
                edge_or_label, prop = target.split(".")
                d = ((spec.get("edges") or {}).get(edge_or_label) or (spec.get("nodes") or {}).get(edge_or_label) or {})
                vals = ((d.get("properties") or {}).get(prop) or {}).get("values") or []
                hits = [v for v in vals if isinstance(v, str) and v.lower() in words]
                if hits:
                    out[target] = {"kind": "value", "name": target, "values": hits}
            elif target in (spec.get("edges") or {}):
                out[target] = {"kind": "edge", "name": target,
                               "links": sum(n for (_, t, _), n in ix.patterns.items() if t == target), "via": w}
            elif target in (spec.get("nodes") or {}):
                out[target] = {"kind": "label", "name": target,
                               "records": sum(ix.labels[x] for x in ix.descendants(target)), "via": w}
    return sorted(out.values(), key=lambda x: (x["kind"], x["name"]))


# ------------------------------------------------------------------------------------------ plan diagnostics
def _suggest(word: str, choices) -> list[str]:
    return difflib.get_close_matches(word, sorted(choices), n=3, cutoff=0.6)


def explain(doc: dict, spec: dict, plan: dict, index: Index | None = None, evidence_index=None) -> dict:
    """Diagnostics for a plan on this document, each with where it is, what it found and a suggested repair, and the
    rows each stage kept when the plan runs. ``ok`` is false when the plan cannot run or a step can never match in this
    document; warnings name what is legal but probably not meant. The plan is never changed."""
    ix = index or Index(doc, spec)
    diags: list[dict] = []

    def diag(level: str, where: str, message: str, suggest: Any = None) -> None:
        diags.append({"level": level, "where": where, "message": message, **({"suggest": suggest} if suggest else {})})

    try:
        pgraph_query.check_plan_shape(plan)
        for i, f in enumerate([f for f in (plan.get("where") or []) + ((plan.get("match") or {}).get("where") or [])]):
            if f.get("op") not in pgraph_query.VAR_OPS and not isinstance(f.get("prop"), str):
                raise ScaleError(f"a filter names the property it reads in prop: {f}")
        for st in pgraph_query.node_steps(plan):
            for f in (st.get("where") or []) + (st.get("edge_where") or []):
                if not isinstance(f.get("prop"), str):
                    raise ScaleError(f"a filter of the step {st.get('as')} names the property it reads in prop: {f}")
        gaps = pgraph_query.schema_gaps(plan, spec, values=True)
    except (ScaleError, KeyError, TypeError) as e:
        diag("error", "plan", str(e) if isinstance(e, ScaleError) else f"the plan cannot be read: {type(e).__name__} {e}")
        return {"ok": False, "diagnostics": diags}
    for path in pgraph_query.unread_keys(plan):
        parent, _, key = path.rpartition(".")
        last = parent.rsplit(".", 1)[-1] if parent else ""
        kind = next((k for pat, k in ((r"(edge_)?where\[\d+\]$", "filter"), (r"(steps|exists|absent)\[\d+\]$", "step"),
                                       (r"match$", "match"), (r"order_by\[\d+\]$", "order_by"),
                                       (r"aggregate\[\d+\]$", "aggregate"), (r"having\[\d+\]$", "having"),
                                       (r"text$", "text")) if re.match(pat, last)), None) if parent else None
        key = key or path
        pool = pgraph_query.PART_KEYS[kind] if kind else pgraph_query.PLAN_KEYS
        diag("error", path, f"the engine does not read {key!r} here: it does nothing",
             {"did_you_mean": _suggest(key, pool)})
    for g in gaps:
        m = re.match(r"(label|edge type) (\S+) is not declared", g)
        if m:
            pool = spec["nodes"] if m.group(1) == "label" else spec["edges"]
            diag("error", m.group(2), g, {"did_you_mean": _suggest(m.group(2), pool)})
            continue
        m = re.match(r"(\S+)\.(\S+) is not declared", g)
        if m:
            d = (spec["nodes"].get(m.group(1)) or spec["edges"].get(m.group(1)) or {})
            diag("error", f"{m.group(1)}.{m.group(2)}", g,
                 {"did_you_mean": _suggest(m.group(2), list((d.get("properties") or {})) + ["name", "id"])})
            continue
        m = re.match(r"(\S+)\.(\S+) has no value (.+)", g)
        if m:
            d = (spec["nodes"].get(m.group(1)) or spec["edges"].get(m.group(1)) or {})
            prop = (d.get("properties") or {}).get(m.group(2)) or {}
            vals = prop.get("values") or (prop.get("items") or {}).get("values") or []
            diag("error", f"{m.group(1)}.{m.group(2)}", g, {"values": vals[:40]})
            continue
        diag("error", "plan", g)
    root = plan["match"].get("as", "self")
    labels: dict[str, set[str]] = {}
    if plan["match"].get("label"):
        labels[root] = ix.descendants(plan["match"]["label"]) if plan["match"]["label"] in spec["nodes"] else set()
    elif plan["match"].get("id"):
        nid = plan["match"]["id"]
        if nid not in ix.nodes:
            diag("error", "match.id", f"the graph has no record {nid}",
                 {"candidates": [c["id"] for c in ground(doc, spec, nid.rsplit("/", 1)[-1].replace("-", " "),
                                                          index=ix)["candidates"][:5]]})
            labels[root] = set()
        else:
            labels[root] = {ix.nodes[nid]["label"]}
    plan_c = __import__("copy").deepcopy(plan)
    pgraph_query.fill_from(plan_c.get("steps") or [], root)

    def walk(steps: list, scope: dict[str, set[str]], where: str, soft: bool = False) -> None:
        for i, st in enumerate(steps):
            at = f"{where}[{i}]"
            if any(k in st for k in pgraph_query.PATTERNS):
                kind = "exists" if "exists" in st else "absent"
                alts = pgraph_query.branches(st)
                for j, b in enumerate(alts):    # an alternative finding nothing is what an any asks of the others
                    walk(b, dict(scope), f"{at}.{kind}" + (f".any[{j}]" if len(alts) > 1 else ""),
                         soft or kind == "absent" or len(alts) > 1)
                continue
            level = "info" if soft or st.get("optional") else "error"     # finding nothing is what absent asks
            if "edge" not in st:
                if st.get("as"):
                    scope.setdefault(st["as"], set())
                continue
            src = st.get("from", root)
            have = scope.get(src) or set()
            types = set().union(*(pgraph_query.Graph.edge_types(_Spec(spec), e) for e in pgraph_query.edge_names(st)
                                  if e in spec["edges"])) if pgraph_query.edge_names(st) else set()
            d = st.get("direction", "out")
            reach: Counter = Counter()
            back: Counter = Counter()
            for (s, t, u), n in ix.patterns.items():
                if t not in types:
                    continue
                if d in ("out", "both") and s in have:
                    reach[u] += n
                if d in ("in", "both") and u in have:
                    reach[s] += n
                if d == "out" and u in have:
                    back[s] += n
                if d == "in" and s in have:
                    back[u] += n
            to = st.get("to")
            want = ix.descendants(to) if to and to in spec["nodes"] else None
            hops = pgraph_query.hops_of(st)
            if have and not hops:
                got = sum(n for lab, n in reach.items() if want is None or lab in want)
                if not reach:
                    sug = {"reverse_direction": {"in": "out", "out": "in"}.get(d)} if back else {}
                    route = _two_step(ix, have, types, want)
                    if route:
                        sug["two_step_routes"] = route
                    pairs = sorted({t for (s, t, u) in ix.patterns if s in have}
                                   if d != "in" else {t for (s, t, u) in ix.patterns if u in have})
                    diag(level, at, f"no {'/'.join(pgraph_query.edge_names(st))} link {'leaves' if d == 'out' else 'reaches' if d == 'in' else 'touches'} "
                         f"a {'/'.join(sorted(have))} in this graph", {**sug, "edges_in_use": pairs[:15]})
                elif want is not None and got == 0:
                    targets = dict(reach.most_common(8))
                    anc = ix.common_ancestor(set(reach))
                    diag(level, at, f"{'/'.join(pgraph_query.edge_names(st))} from {'/'.join(sorted(have))} never "
                         f"reaches a {to} in this graph; it reaches {', '.join(f'{k} ({v})' for k, v in targets.items())}",
                         {"to": sorted(targets), **({"or_parent_label": anc} if anc else {}), "or_omit_to": True})
                elif want is not None:
                    other = {k: v for k, v in reach.items() if k not in want}
                    if other:
                        anc = ix.common_ancestor(set(reach))
                        diag("info", at, f"to: {to} keeps {got} of {sum(reach.values())} links; the others reach "
                             f"{', '.join(f'{k} ({v})' for k, v in sorted(other.items()))}",
                             {"to_covering_all": anc} if anc and anc != to else None)
            if hops and want is not None and st.get("as") not in scope:
                inter = {lab for (s, t, u) in ix.patterns if t in types for lab in (s, u)}
                if not inter & want:
                    diag(level, at, f"no {to} takes part in a {'/'.join(pgraph_query.edge_names(st))} link here",
                         {"labels_in_these_links": sorted(inter)[:10]})
            scope[st["as"]] = (want if want is not None else set(reach) or set()) if st["as"] not in scope else scope[st["as"]]
            for f in st.get("where") or []:
                _check_filter(ix, spec, f, scope[st["as"]], at, diag)
    scope = dict(labels)
    walk(plan_c.get("steps") or [], scope, "steps")
    for f in plan_c["match"].get("where") or []:
        _check_filter(ix, spec, f, labels.get(root, set()), "match.where", diag)
    for i, f in enumerate(plan_c.get("where") or []):
        if f.get("op") not in pgraph_query.VAR_OPS:
            _check_filter(ix, spec, f, scope.get(f.get("var", root), set()), f"where[{i}]", diag)
    out = {"ok": not any(x["level"] == "error" for x in diags), "diagnostics": diags}
    if out["ok"] or all(x["level"] != "error" or x["where"].startswith("steps") for x in diags):
        try:
            res = pgraph_query.run(doc, spec, plan, evidence_index)
            out.update(status=res["status"], returned=res.get("returned"),
                       stages=[{k: v for k, v in s.items() if k in ("kind", "from", "as", "edge", "direction", "rows_in",
                                                                      "rows_out", "left_out_by_reason", "absence_undecided",
                                                                      "rows_not_evaluated", "groups")}
                               for s in res["coverage"].get("steps") or []] if res.get("coverage") else [])
            first_zero = next((s for s in out["stages"] if s.get("rows_in") and not s.get("rows_out")), None)
            if first_zero:
                diag("warning", "stages", f"the {first_zero['kind']} stage{' ' + first_zero['as'] if first_zero.get('as') else ''} "
                     f"kept 0 of {first_zero['rows_in']} rows: check it before reading the answer as an absence")
                out["ok"] = out["ok"]
        except ScaleError as e:
            diag("error", "run", str(e))
            out["ok"] = False
    return out


class _Spec:
    """The part of a Graph that edge_types reads (the spec), to expand edge types without building a graph."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.__dict__["_edge_types"] = {}


def _two_step(ix: Index, have: set[str], types: set[str], want: set[str] | None) -> list[str]:
    """Routes the graph uses from ``have`` to the records an edge of ``types`` touches through one intermediate label:
    'Catalyst <-HAS_FORMULATION- CatalystSample <-USES_CATALYST- CatalyticTest' for a USES_CATALYST asked of a
    Catalyst. Each is a suggestion with its link counts, never applied."""
    out = []
    for (s, t, u), n in ix.patterns.items():
        if t not in types:
            continue
        for mid, far, arrow in ((s, u, "out"), (u, s, "in")):
            if want is not None and far not in want:
                continue
            for (a, e, b), m in ix.patterns.items():
                if a in have and b == mid:
                    first = f"{a} -{e}-> {mid}"
                elif b in have and a == mid:
                    first = f"{b} <-{e}- {mid}"
                else:
                    continue
                second = f"-{t}-> {far}" if arrow == "out" else f"<-{t}- {far}"
                out.append((m + n, f"{first} {second} ({m}, {n} links)"))
    return [r for _, r in sorted(set(out), key=lambda x: -x[0])[:4]]


def _check_filter(ix: Index, spec: dict, f: dict, labels: set[str], where: str, diag) -> None:
    """A filter's unit against the units the document uses for that property, and an id against the records."""
    prop, op = f.get("prop"), f.get("op", "eq")
    if prop == "id" and op in ("eq", "in"):
        want = f.get("value") if isinstance(f.get("value"), list) else [f.get("value")]
        missing = [x for x in want if isinstance(x, str) and x not in ix.nodes]
        if missing:
            diag("error", where, f"the graph has no record {', '.join(missing[:5])}",
                 {"ground": "scale graph ground <graph> \"<name>\" to find the record"})
        return
    if not (pgraph_query.numeric_filter(f) and isinstance(f.get("unit"), str) and prop):
        return
    path = pgraph_query.parse_path(prop)[0]
    units: Counter = Counter()
    for n in ix.nodes.values():
        if labels and n["label"] not in labels:
            continue
        v = (n.get("props") or {}).get(path)
        for _, x in pgraph_query.results.values_in({path: v}) if v is not None else []:
            if isinstance(x, dict) and pgraph_query._is_number(x.get("value") if x.get("value") is not None else x.get("lower")):
                units[str(x.get("unit"))] += 1
    if units and f["unit"] not in units:
        group = pgraph_query._GROUP.get(f["unit"], (None,))[0]
        convertible = sorted(u for u in units if pgraph_query._GROUP.get(u, (None,))[0] == group) if group else []
        diag("warning", where, f"{prop} in {f['unit']}: no value of these records is in {f['unit']}; the units in use are "
             f"{', '.join(f'{u} ({n})' for u, n in units.most_common(8))}",
             {"convert": True, "converts": convertible} if convertible and not f.get("convert") else
             {"units_in_use": [u for u, _ in units.most_common(8)],
              **({"did_you_mean": difflib.get_close_matches(f["unit"], list(units), n=2, cutoff=0.3)
                  or [u for u in units if f["unit"].strip("°").lower() == u.strip("°").lower()]} if units else {})})
    elif units and len(units) > 1 and not f.get("convert"):
        diag("info", where, f"{prop}: {units[f['unit']]} values in {f['unit']}, {sum(units.values()) - units[f['unit']]} in "
             f"other units ({', '.join(u for u in units if u != f['unit'])}), not compared",
             {"convert": True} if pgraph_query._GROUP.get(f["unit"]) else None)


# ------------------------------------------------------------------------------------------ profiles
PROFILE_EXAMPLES = 3
PROFILE_TEXT = 100


def _short(v: Any) -> Any:
    """A value as a profile shows it: a value object as reported (or its number and unit), text cut to PROFILE_TEXT."""
    if isinstance(v, dict) and ("value" in v or "lower" in v or "status" in v):
        if v.get("status") not in (None, "present"):
            return f"({v['status']})"
        if isinstance(v.get("as_reported"), str):
            v = v["as_reported"]
        else:
            num = v.get("value") if v.get("value") is not None else f"{v.get('lower')}-{v.get('upper')}"
            v = f"{num} {v.get('unit') or ''}".strip()
    if isinstance(v, (dict, list)):
        import json
        v = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    s = str(v)
    return s if len(s) <= PROFILE_TEXT else s[: PROFILE_TEXT - 1] + "…"


def profile(doc: dict, spec: dict, label: str | None = None, edge: str | None = None, ids: list | None = None,
            index: Index | None = None) -> dict:
    """What a set of records holds: every property in use on them (records of ``label`` and the labels that are it, links
    of ``edge`` and its specializations, or the records ``ids`` names), each with how many records fill it, the statuses
    of its values, their units, sub-fields (a map's or a value's keys) and a few examples; how many evidence items they
    carry, quoted or withheld (never the quotes), from how many sources; and, for records, the links they have. It
    reads the document as curated: a property no record fills is not in the list, which says nothing of the sources."""
    import json
    ix = index or Index(doc, spec)
    if sum(x is not None for x in (label, edge, ids)) != 1:
        raise ScaleError("profile: give one of label, edge or ids")
    if label is not None:
        if label not in (spec.get("nodes") or {}):
            raise ScaleError(f"profile: label {label!r} is not declared")
        labels = ix.descendants(label)
        recs = [n for n in ix.nodes.values() if n["label"] in labels]
        what = {"label": label, **({"includes": sorted(labels - {label})} if len(labels) > 1 else {})}
    elif edge is not None:
        if edge not in (spec.get("edges") or {}):
            raise ScaleError(f"profile: edge type {edge!r} is not declared")
        types = pgraph_query.Graph.edge_types(_Spec(spec), edge)
        recs = [lk for lk in doc.get("links") or [] if lk.get("type") in types]
        what = {"edge": edge}
    else:
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
            raise ScaleError("profile: ids is a list of record ids")
        links = {lk["id"]: lk for lk in doc.get("links") or [] if lk.get("id")}
        recs = [ix.nodes.get(i) or links.get(i) for i in dict.fromkeys(ids)]
        missing = [i for i, r in zip(dict.fromkeys(ids), recs) if r is None]
        recs = [r for r in recs if r is not None]
        what = {"ids": len(recs), **({"not_in_graph": missing[:20]} if missing else {})}
    fields: dict[str, dict] = {}
    ev_items = quoted = withheld = 0
    srcs: set = set()
    for r in recs:
        for k, v in (r.get("props") or {}).items():
            if k == "evidence":
                for ev in v if isinstance(v, list) else []:
                    if isinstance(ev, dict):
                        ev_items += 1
                        srcs.add(ev.get("source"))
                        if ev.get("quote"):
                            quoted += 1
                        elif "withheld" in str(ev.get("note") or ""):
                            withheld += 1
                continue
            f = fields.setdefault(k, {"field": k, "filled": 0, "status": {}, "units": {}, "sub": {}, "examples": []})
            f["filled"] += 1
            vals = [v] if not isinstance(v, list) else v
            for x in vals:
                if isinstance(x, dict) and ("value" in x or "lower" in x or "status" in x):
                    st = x.get("status") or "present"
                    f["status"][st] = f["status"].get(st, 0) + 1
                    if x.get("unit") is not None:
                        u = str(x["unit"])
                        f["units"][u] = f["units"].get(u, 0) + 1
                    for sk in x:
                        if sk not in ("value", "unit", "status"):
                            f["sub"][sk] = f["sub"].get(sk, 0) + 1
                elif isinstance(x, dict):
                    for sk in x:
                        f["sub"][sk] = f["sub"].get(sk, 0) + 1
            ex = _short(v)
            if len(f["examples"]) < PROFILE_EXAMPLES and ex not in f["examples"]:
                f["examples"].append(ex)
    out_fields = []
    for f in sorted(fields.values(), key=lambda f: (-f["filled"], f["field"])):
        g = {"field": f["field"], "filled": f["filled"], "of": len(recs)}
        for k in ("status", "units", "sub"):
            if f[k]:
                g[k] = dict(sorted(f[k].items(), key=lambda kv: -kv[1])[:12])
        g["examples"] = f["examples"]
        out_fields.append(g)
    res = {"profile": what, "records": len(recs), "fields": out_fields,
           "evidence": {"items": ev_items, "quoted": quoted, "withheld": withheld, "sources": len(srcs - {None})}}
    if label is not None or ids is not None:
        out, inc = defaultdict(int), defaultdict(int)
        rid = {r.get("id") for r in recs}
        for lk in doc.get("links") or []:
            if lk.get("source") in rid:
                out[lk.get("type")] += 1
            if lk.get("target") in rid:
                inc[lk.get("type")] += 1
        res["links"] = {"out": dict(sorted(out.items(), key=lambda kv: -kv[1])),
                        "in": dict(sorted(inc.items(), key=lambda kv: -kv[1]))}
    from . import pgraph
    res["access"] = pgraph_query.document_access(doc, pgraph.embargo_today())
    res["note"] = ("what these records hold as curated: read a field before saying it is not recorded (a note, a date, a "
                   "basis); examples are cut, quotes never shown")
    return res
