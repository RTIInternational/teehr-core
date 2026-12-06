"""The metrics reference (docs/metrics.md) matches the registry."""

import importlib.util
import re
from pathlib import Path

from teehr_core.metrics.catalog import FAMILIES, PARAMETERS, catalog
from teehr_core.metrics.registry import METRICS

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("metrics_doc", ROOT / "scripts/metrics_doc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_page_is_up_to_date():
    page = (ROOT / "docs/metrics.md").read_text()
    assert page == _script().render(), "run: uv run python scripts/metrics_doc.py"


def test_every_metric_parameter_and_family_is_described():
    entries = catalog()
    assert {e["name"] for e in entries} == set(METRICS)
    assert {p for e in entries for p in e["parameters"]} <= set(PARAMETERS)
    assert {e["family"] for e in entries} <= set(FAMILIES)


def test_every_metric_has_a_formula_markdown_can_carry():
    from teehr_core.metrics.registry import FORMULAS, METRICS

    assert set(FORMULAS) == set(METRICS)
    for name, formula in FORMULAS.items():
        assert "|" not in formula, f"{name}: a | breaks Markdown tables (use \\lvert)"
        assert formula.count("{") == formula.count("}"), f"{name}: unbalanced braces"
        assert "$" not in formula, f"{name}: the page adds the $$ delimiters"
        # GitHub applies Markdown's backslash escapes before the math: \# reaches it as #.
        escaped = re.findall(r"\\[!-/:-@\[-`{-~]", formula)
        assert not escaped, f"{name}: Markdown would unescape {escaped}"
    # The page's other math too (the notation table).
    page = (ROOT / "docs" / "metrics.md").read_text()
    for math in re.findall(r"\$+[^$]+\$+", page):
        assert not re.findall(r"\\[!-/:-@\[-`{-~]", math), math
