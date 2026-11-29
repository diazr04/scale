# Query plans and answering: one page

The short reference for writing plans and answers; [querying.md](querying.md) and [answering.md](answering.md) say
why and give every detail.

## A plan

```yaml
match: {label: CatalyticTest, as: t, where: [{prop: name, op: contains, value: copper}]}   # or {id: ..., as: x}
steps:
  - {from: t, edge: USES_CATALYST, to: CatalystSample, as: s}          # follow a link (direction: in | both)
  - {from: s, edge: HAS_FORMULATION, to: Catalyst, as: c}
  - {from: c, edge: HAS_COMPONENT, to: ChemicalSpecies, as: x, where: [{prop: formula, op: eq, value: ZnO}]}
  - {from: t, edge: REPORTED_IN, to: Source, as: src, optional: true}   # optional: keeps rows without one
where: [{var: t, prop: temperature, op: le, value: 250, unit: "°C"}]  # numeric filters state their unit
return: [t.name, t.temperature, c.name]
evidence: true          # each row's sources, locators, quotes
limit: 200              # the default; a cut is named in limitations
```

- `to` includes the labels that are it (Instrument: ProcessUnit and Reactor); omit `to` for any label. An `edge`
  includes its specializations; `edge: [A, B]` is either.
- Ops: `eq ne in contains matches lt le gt ge exists missing`. Text ignores case except formulas (CO is not Co).
- Units: compared only as spelled (`mPa` is not `MPa`); `convert: true` converts temperature, absolute pressure and
  time exactly; nothing else is converted. One plan per unit and basis otherwise.
- `comparison: scientific` to compare or rank values (by unit, context and kind); `entries` steps bind one result.

## Reasoning in one plan

| Need | Write |
|---|---|
| the same record twice (a join) | a step whose `as` names a bound variable |
| two records differ / each pair once | `where: [{var: a, op: differs, other: b}]`, `op: before` |
| a chain of any length, a loop | `{from: u, edge: FEEDS_INTO, hops: {min: 1}, as: d}`; `as: u` finds loops |
| what is / is not there | `{from: x, exists: [steps]}`, `{from: x, absent: [steps]}`; either: `{any: [[...], [...]]}` |
| counts, earliest, top k | `group_by: [x]`, `aggregate: [{fn: count_distinct, var: src, as: n}, {fn: min, var: src, prop: year, as: first}]`, `having`, `order_by: [{prop: n, desc: true}]`, `limit_ties: true` |

Count records with `count_distinct`, not rows. An absence that cannot be decided is left out (`absence_undecided`),
never taken as one.

## Answering, in this order

1. **Ground** each name: `scale graph ground G "zinc oxide"` (`--element` for any compound). Ambiguous: choose or ask.
2. **Look** before reading: `scale graph query G plan.yaml` gives the summary (sizes, stages, first rows, no
   evidence); you rarely need more, since claims name records and `cite: auto` fetches their evidence. Pages with
   evidence: `--format model --offset N`; everything: `--format json`.
3. **Profile** the records before saying something is not recorded: `scale graph profile G --label Source` (or
   `--edge E`, `--plan p.yaml --var x`): every field, note, basis, date in use.
4. **Diagnose** an empty or small result: `scale graph explain G plan.yaml`.
5. **Two routes** for a discovery, an exhaustive list or an absence: `scale graph retrieve G request.yaml` (plans with
   `key`, a search with `label`, `checks: <route>`); take an absence's wording from its `completeness`.
6. **Finish finding, then claim**: typed claims (value, relation, count, absence, interpretation, own) with
   `cite: auto`, `says` on the sentence a claim backs.
7. **Write the answer with one command**: `scale graph render-answer G claims.json --lead "..." --limits "..." --out
   answer.md`. It cites, writes each fact once and checks (claims, and the numbers, records and absences in the lead
   and limits); fix what it prints and run it again. `answer.md` is the answer: give it as written.

```json
[{"kind": "value", "record": "<id>", "path": "temperature", "value": {"value": 250, "unit": "°C"}, "cite": "auto"},
 {"kind": "relation", "from": "<id>", "edge": "USES_CATALYST", "to": "<id>", "cite": "auto"},
 {"kind": "count", "value": 7, "plan": {"...": "..."}, "var": "s", "says": "Seven sources report it."},
 {"kind": "absence", "wording": "not_found", "retrieve": {"routes": ["..."]}, "says": "No test above 400 °C was found."}]
```

Status words: `answered`, `no_matching_record` (none in this graph), `missing_context` (values not comparable or
missing), `schema_gap` (the schema cannot say it). An absence in this graph is not an absence in the literature.
