"""A graph kept as one part per source (scale.graphparts; docs/graph-parts.md): split and build give back the same
document, the parts refuse a record in the wrong place, and a subset keeps what its sources reach."""

import copy
import json

import pytest

from conftest import REPO
from scale import graphparts as gp
from scale.cli import main
from scale.util import ScaleError, dump_canonical, load_doc

METHANOL = REPO / "examples/methanol-synthesis-public"           # kept as parts: load_doc builds it


def tiny() -> dict:
    """Two sources sharing one species, a person who wrote one of them, and the graph's organisation."""
    n = lambda i, label, **p: {"id": i, "label": label, "props": p}
    lk = lambda i, t, s, d, **p: {"id": i, "type": t, "source": s, "target": d, "props": p}
    ev = lambda src: [{"source": src, "quote": "q", "locator": "p. 1"}]
    return {"directed": True, "multigraph": True,
            "graph": {"graph_id": "ex:t/graph", "schema_version": "0.2.0", "stewardship": {"contributed_by": ["ex:t/org/o"]}},
            "nodes": [n("ex:t/source/a", "Source"), n("ex:t/source/b", "Source"),
                      n("ex:t/a/catalyst/c1", "Catalyst"), n("ex:t/b/catalyst/c2", "Catalyst"),
                      n("ex:t/species/zno", "ChemicalSpecies", evidence=ev("ex:t/source/a") + ev("ex:t/source/b")),
                      n("ex:t/person/p", "Person"), n("ex:t/org/o", "Organization"), n("ex:t/species/cu", "ChemicalSpecies")],
            "links": [lk("ex:t/a/c1/zno", "HAS_COMPONENT", "ex:t/a/catalyst/c1", "ex:t/species/zno"),
                      lk("ex:t/b/c2/zno", "HAS_COMPONENT", "ex:t/b/catalyst/c2", "ex:t/species/zno"),
                      lk("ex:t/source/b/authored-by/1", "AUTHORED_BY", "ex:t/source/b", "ex:t/person/p"),
                      lk("ex:t/species/zno/near/cu", "RELATED_TO", "ex:t/species/zno", "ex:t/species/cu")]}


def test_a_graph_splits_into_one_part_per_source_and_builds_back():
    doc = tiny()
    parts = gp.split(doc)
    assert sorted(parts["sources"]) == ["a", "b"]
    assert [n["id"] for n in parts["sources"]["a"]["nodes"]] == ["ex:t/source/a", "ex:t/a/catalyst/c1"]
    assert [lk["id"] for lk in parts["sources"]["b"]["links"]] == ["ex:t/b/c2/zno", "ex:t/source/b/authored-by/1"]
    assert {n["id"] for n in parts["shared"]["nodes"]} == {"ex:t/species/zno", "ex:t/person/p", "ex:t/org/o", "ex:t/species/cu"}
    assert [lk["id"] for lk in parts["shared"]["links"]] == ["ex:t/species/zno/near/cu"]
    built = gp.build(parts)
    assert dump_canonical(built) == dump_canonical({**doc, "nodes": sorted(doc["nodes"], key=lambda n: n["id"]),
                                                    "links": sorted(doc["links"], key=lambda lk: lk["id"])})


def test_the_methanol_graph_builds_back_exactly_from_its_parts(tmp_path):
    doc = load_doc(METHANOL)
    parts = gp.split(doc)
    assert len(parts["sources"]) == 55 and parts["sources"] == gp.read_parts(METHANOL)["sources"]
    gp.write_parts(parts, tmp_path)
    assert dump_canonical(load_doc(tmp_path)) == dump_canonical(doc)   # load_doc builds a folder kept as parts
    assert main(["graph", "build", str(tmp_path), "--check"]) == 0


def test_the_parts_refuse_a_record_in_the_wrong_place():
    parts = gp.split(tiny())
    bad = copy.deepcopy(parts)
    bad["sources"]["a"]["nodes"].append(bad["sources"]["b"]["nodes"].pop())          # b's catalyst in a's part
    assert any("node ex:t/b/catalyst/c2 belongs in sources/b.json" in p for p in gp.problems(bad))
    bad = copy.deepcopy(parts)
    bad["shared"]["nodes"].append({"id": "ex:t/a/catalyst/c1", "label": "Catalyst"})  # one id in two parts
    assert any("is also in" in p for p in gp.problems(bad))
    bad = copy.deepcopy(parts)
    bad["sources"]["a"]["schema_version"] = "0.1.0"
    assert any("sources/a.json: schema_version '0.1.0'" in p for p in gp.problems(bad))
    bad = copy.deepcopy(parts)
    bad["shared"]["nodes"] = [n for n in bad["shared"]["nodes"] if n["id"] != "ex:t/species/cu"]
    with pytest.raises(ScaleError, match="refers to ex:t/species/cu, which no part holds"):
        gp.build(bad)
    doc = tiny()
    doc["links"].append({"id": "ex:t/a/c1/same-as", "type": "SAME_AS", "source": "ex:t/a/catalyst/c1",
                         "target": "ex:t/b/catalyst/c2", "props": {}})
    with pytest.raises(ScaleError, match="joins the records of two sources"):
        gp.split(doc)


def test_a_subset_keeps_what_its_sources_reach_and_only_their_evidence():
    sub = gp.subset(gp.split(tiny()), ["a"], header={"graph_id": "ex:t/graph/a"})
    assert list(sub["sources"]) == ["a"] and sub["header"]["graph"]["graph_id"] == "ex:t/graph/a"
    shared = {n["id"]: n for n in sub["shared"]["nodes"]}
    # zno (a's catalyst), cu (through zno), the organisation the header names; not b's author
    assert set(shared) == {"ex:t/species/zno", "ex:t/species/cu", "ex:t/org/o"}
    assert [e["source"] for e in shared["ex:t/species/zno"]["props"]["evidence"]] == ["ex:t/source/a"]
    assert gp.build(sub)["graph"]["graph_id"] == "ex:t/graph/a"
    with pytest.raises(ScaleError, match="no such sources: z"):
        gp.subset(gp.split(tiny()), ["z"])


def test_build_writes_the_graph_and_check_finds_a_stale_copy(tmp_path, capsys):
    gp.write_parts(gp.split(tiny()), tmp_path)
    assert main(["graph", "build", str(tmp_path), "--check"]) == 0                  # no built copy: the parts build
    assert main(["graph", "build", str(tmp_path)]) == 0
    built = tmp_path / f"{tmp_path.name}.graph.json"
    assert json.loads(built.read_text())["graph"]["graph_id"] == "ex:t/graph"
    assert main(["graph", "build", str(tmp_path), "--check"]) == 0
    built.write_text("{}\n")
    assert main(["graph", "build", str(tmp_path), "--check"]) == 1
    assert "is not what its parts build" in capsys.readouterr().err


def test_the_flat_layout_and_the_parts_layout_read_to_the_same_document(tmp_path):
    flat, nested = tmp_path / "flat", tmp_path / "nested"
    gp.write_parts(gp.split(tiny()), flat)                                       # a new folder is flat
    assert (flat / "header.json").is_file() and not (flat / "parts").exists()
    (nested / "parts").mkdir(parents=True)
    for f in flat.iterdir():
        f.rename(nested / "parts" / f.name)
    assert gp.parts_root(flat) == flat and gp.parts_root(nested) == nested / "parts"
    assert gp.parts_root(tmp_path / "new") == tmp_path / "new"
    gp.write_parts(gp.split(tiny()), flat)
    assert gp.is_parts_folder(flat) and gp.is_parts_folder(nested) and not gp.is_parts_folder(tmp_path)
    assert dump_canonical(load_doc(flat)) == dump_canonical(load_doc(nested)) == dump_canonical(gp.build(gp.split(tiny())))
    assert gp.part_path(flat, "sources/a.json") == "sources/a.json"
    assert gp.part_path(nested, "sources/a.json") == "parts/sources/a.json"
    # the built graph beside the flat header is never read as a part
    assert main(["graph", "build", str(flat)]) == 0 and (flat / "flat.graph.json").is_file()
    assert dump_canonical(load_doc(flat)) == dump_canonical(load_doc(nested))
    assert main(["graph", "build", str(flat), "--check"]) == 0


def test_writing_parts_keeps_a_folders_layout(tmp_path):
    nested = tmp_path / "nested"
    (nested / "parts").mkdir(parents=True)
    gp.write_parts(gp.split(tiny()), tmp_path / "seed")
    (tmp_path / "seed" / "header.json").rename(nested / "parts" / "header.json")
    root = gp.write_parts(gp.split(tiny()), nested)                              # an older folder stays in parts/
    assert root == nested / "parts" and sorted(p.name for p in nested.iterdir()) == ["parts"]
    assert sorted(p.name for p in (nested / "parts" / "sources").iterdir()) == ["a.json", "b.json"]
    assert gp.write_parts(gp.split(tiny()), tmp_path / "new") == tmp_path / "new"
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == ["header.json", "shared.json", "sources"]


def test_a_folder_with_two_headers_is_refused(tmp_path, capsys):
    gp.write_parts(gp.split(tiny()), tmp_path)
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "header.json").write_text((tmp_path / "header.json").read_text())
    for call in (gp.parts_root, gp.read_parts, load_doc, lambda f: gp.write_parts(gp.split(tiny()), f)):
        with pytest.raises(ScaleError, match="both header.json and parts/header.json"):
            call(tmp_path)
    assert main(["graph", "build", str(tmp_path), "--check"]) != 0
    assert "both header.json and parts/header.json" in capsys.readouterr().err
