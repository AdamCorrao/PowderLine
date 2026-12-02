"""No private id reaches the public text of a recipe schema (A187).

A pydantic model's docstring is its ``description`` in the JSON Schema (``model_json_schema()``), and so is a
field's ``description``: both are public, like the generated field tables built from them. Private ids (the
maintainers' decision and review labels) may appear in code comments and in the docstrings of functions, never
there. EB-NN and KI-NN are public ids and are allowed.
"""
from __future__ import annotations

import importlib
import json
import re

import pytest

from powderline import registry
from powderline.schema_core import EngineRecipe

pytestmark = pytest.mark.core

#: Forms of the private ids (A187, MPD-36): A-, P-, R-, DC-, T- ids, re/NN, the MAUD plan's and register's ids.
PRIVATE_ID = re.compile(
    r"\b(?:A\d{1,3}(?:\.\d+)?|P-\d{2}|DC-\d{2}|R\d{1,2}|T\d|re/\d{2}|"
    r"(?:MQ|MD|MDQ|MPD|MPO|MPL|MR)-\d+|MG[1-7]|MP[0-7](?:\.\d+)?)\b")


def _recipe_models():
    for name in registry.available():
        module = importlib.import_module(f"powderline.gateways.{name}.schema")
        for obj in vars(module).values():
            if isinstance(obj, type) and issubclass(obj, EngineRecipe) and obj.__module__ == module.__name__ \
                    and "schema_name" in obj.model_fields:
                yield f"{name}.{obj.__name__}", obj


MODELS = sorted(_recipe_models())


def _descriptions(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                yield path, value
            else:
                yield from _descriptions(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _descriptions(value, f"{path}/{i}")


@pytest.mark.parametrize("label, model", MODELS, ids=[m[0] for m in MODELS])
def test_no_private_id_in_a_recipe_json_schema(label, model):
    found = [(path, PRIVATE_ID.search(text).group(0))
             for path, text in _descriptions(model.model_json_schema()) if PRIVATE_ID.search(text)]
    assert not found, f"{label}: private ids in public descriptions: {found}"


def test_every_engine_is_scanned():
    assert {label.split(".")[0] for label, _m in MODELS} >= {"gsasii", "topas", "easydiffraction", "maud"}


@pytest.mark.parametrize("text", ["(A22.7)", "A119", "P-48", "MPD-41", "MQ-71", "re/06", "DC-31", "R40", "MP0.15"])
def test_the_pattern_catches_each_private_form(text):
    assert PRIVATE_ID.search(f"described here {text}.")


@pytest.mark.parametrize("text", ["EB-77", "KI-13", "U11", "P 21/c", "Fd-3m:2", "Mo K-alpha", "0.1.0"])
def test_the_pattern_spares_public_text(text):
    assert not PRIVATE_ID.search(text)


def test_the_scan_reads_model_and_field_descriptions():
    """Must fail on a leak: a model docstring and a field description carrying a private id are both found."""
    from pydantic import Field

    from powderline.schema_core import CoreModel

    class Leaky(CoreModel):
        """A block (A123)."""

        x: int = Field(description="see MPD-41")

    texts = [text for _path, text in _descriptions(json.loads(json.dumps(Leaky.model_json_schema())))]
    assert sum(bool(PRIVATE_ID.search(t)) for t in texts) == 2
