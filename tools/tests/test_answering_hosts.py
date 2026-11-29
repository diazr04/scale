"""One answering contract across hosts: the explorer, the agent tools (MCP, Python) and the query-graph skill offer the
same answering tools, reaching the same code (docs/answering.md)."""

import re

from conftest import REPO
from scale.api import TOOLS

ANSWERING = {"describe", "stats", "search", "query", "ground", "explain", "profile", "retrieve", "pattern", "check_answer",
             "render_answer"}
CLI = {"describe": "describe", "stats": "stats", "search": "search", "query": "query", "ground": "ground",
       "explain": "explain", "profile": "profile", "retrieve": "retrieve", "pattern": "pattern", "check_answer": "check-answer",
       "render_answer": "render-answer"}


def explorer_tools() -> set[str]:
    js = (REPO / "site/explorer.js").read_text()
    block = js[js.index("const OWN_TOOLS = ["): js.index("];", js.index("const OWN_TOOLS = ["))]
    return set(re.findall(r'\{ name: "([a-z_]+)"', block))


def test_the_explorer_offers_every_answering_tool_and_each_is_an_agent_tool():
    offered = explorer_tools()
    assert ANSWERING <= offered, ANSWERING - offered
    api = {t["name"] for t in TOOLS}
    for name in ANSWERING:
        assert f"scale_{name}" in api, name
    js = (REPO / "site/explorer.js").read_text()
    for name in ANSWERING - {"pattern"}:                      # each dispatched to the toolkit tool of its name
        assert f'scale("{name}"' in js, name
    assert 'tool: "pattern"' in js


def test_the_skill_allows_the_same_answering_commands():
    skill = (REPO / "skills/query-graph/SKILL.md").read_text()
    for name, cmd in CLI.items():
        assert f"Bash(scale graph {cmd}:*)" in skill, cmd


def test_the_answering_procedure_names_the_same_steps_in_every_host():
    skill = (REPO / "skills/query-graph/SKILL.md").read_text()
    js = (REPO / "site/explorer.js").read_text()
    doc = (REPO / "docs/answering.md").read_text()
    for word in ("ground", "explain", "retrieve", "check", "not found by these routes"):
        assert word in skill and word in js and word in doc, word


def test_the_hosted_service_offers_the_same_answering_tools():
    src = (REPO / "service/scaleweb/agent.py").read_text()
    offered = set(re.findall(r'_tool\("([a-z_]+)"', src))
    assert ANSWERING <= offered, ANSWERING - offered
    for name in ANSWERING:
        assert f'"{name}":' in src, name                      # a handler for each
