"""Every study page keeps the skeleton of studies/README.md: its headings in order, and links that resolve; and the
chart script refuses to pick between two stores for one claim."""

import importlib.util
import re
import shutil
from pathlib import Path

import pytest


def studies() -> Path:
    return Path(__file__).parents[1] / "studies"


def pages() -> list[Path]:
    return sorted(studies().glob("*/README.md"))


def skeleton() -> tuple[str, ...]:
    """studies/README.md, "The skeleton"; `## Lab record` may follow it, last."""
    return ("## Status", "## The question", "## The answer", "## The takeaway", "## What this does and does not show",
            "## Setup", "## Reproduce", "## Files", "## Preregistration", "## Deviations and errata")


def sections(text: str) -> list[str]:
    """The level-2 headings outside code fences."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            out.append(line.strip())
    return out


def test_every_study_folder_has_a_page() -> None:
    assert [p.parent.name for p in pages()] == sorted(d.name for d in studies().iterdir() if d.name.startswith("phase"))


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.parent.name)
def test_page_keeps_the_skeleton(page: Path) -> None:
    text = page.read_text()
    assert re.match(r"# Phase \d+: .+\?\n", text), "the title is '# Phase N: <a question>?'"
    found = sections(text)
    assert tuple(found[: len(skeleton())]) == skeleton(), f"sections {found} do not open with {skeleton()}"
    assert found[len(skeleton()):] in ([], ["## Lab record"]), "after the skeleton only ## Lab record may follow"


@pytest.mark.parametrize("page", pages(), ids=lambda p: p.parent.name)
def test_page_links_resolve(page: Path) -> None:
    for target in links(page.read_text()):
        assert (page.parent / target).exists(), f"{page.parent.name}: broken link {target}"


def mermaid_data(text: str) -> list[str]:
    """Mermaid blocks that draw data (charts); the standard allows mermaid only for how-it-works diagrams."""
    return [b for b in re.findall(r"```mermaid\n(.*?)```", text, re.DOTALL) if re.search(r"^\s*(xychart|pie)", b, re.MULTILINE)]


def links(text: str) -> list[str]:
    """Own absolute links count as repo paths: the root README is also the PyPI page, so a rename must fail here."""
    own = r"https://(?:github\.com/vatsarishabh22/tealeaves/blob|raw\.githubusercontent\.com/vatsarishabh22/tealeaves)/[^/]+/"
    found = [re.sub(own, "", t) for t in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)]
    return [t for t in found if not t.startswith(("http://", "https://"))]


def test_root_readme_draws_no_data_in_mermaid_and_its_links_resolve() -> None:
    root = studies().parent
    text = (root / "README.md").read_text()
    assert mermaid_data(text) == [], "the root README draws data in mermaid; use the study SVGs (studies/README.md)"
    assert [t for t in links(text) if not (root / t).exists()] == []


def test_planted_defects_are_caught() -> None:
    assert mermaid_data("```mermaid\nxychart-beta\n    line [1, 2]\n```\n") != []
    assert mermaid_data("```mermaid\nflowchart LR\n    A --> B\n```\n") == []
    assert links("![c](charts/missing.svg) [p](https://x.org/a)") == ["charts/missing.svg"]
    assert links("![c](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v9/studies/missing.svg)") == [
        "studies/missing.svg"]
    assert links("[p](https://github.com/vatsarishabh22/tealeaves/blob/main/studies/README.md#a)") == ["studies/README.md"]
    good = "# Phase 9: q?\n" + "\n".join(skeleton()) + "\n"
    assert tuple(sections(good)) == skeleton()
    swapped = good.replace("## Setup\n## Reproduce", "## Reproduce\n## Setup")
    assert tuple(sections(swapped)) != skeleton()
    fenced = "# Phase 9: q?\n```\n## Status\n```\n"
    assert sections(fenced) == []


def test_charts_refuse_two_stores_for_one_claim(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("charts", studies() / "charts.py")
    assert spec is not None and spec.loader is not None
    charts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(charts)
    for phase in ("phase1", "phase2"):
        folder = studies() / phase / "stores"
        assert len(charts.stores(folder)) == len(list(folder.glob("*.jsonl"))), f"{phase}: two stores share a claim"
    one = min((studies() / "phase2" / "stores").glob("*.jsonl"))
    shutil.copy(one, tmp_path / one.name)
    shutil.copy(one, tmp_path / f"copy_{one.name}")  # the same claim measured twice, as on a second device
    with pytest.raises(ValueError, match="two stores for"):
        charts.stores(tmp_path)
