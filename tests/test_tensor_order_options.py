"""Tensor order options set from Python are evaluated like YAML ones (issue #37).

Pydantic validates a field when a model is constructed, but not when it is assigned
later. Before the fix, ``tensors.tensor_order_options = [["I | WA", "A"]]`` kept raw
strings: the overlap check skipped them and the mapper read each string character by
character.
"""

import json
import unittest

from accelforge.frontend import arch
from accelforge.frontend.spec import Spec
from accelforge.mapper.FFM.main import map_workload_to_arch
from accelforge.util._setexpressions import InvertibleSet

try:
    from .paths import CURRENT_DIR
except ImportError:
    from paths import CURRENT_DIR

INPUT_FILES = CURRENT_DIR / "input_files"
ARCH = INPUT_FILES / "tensor_order.arch.yaml"
WORKLOAD = INPUT_FILES / "tensor_order.workload.yaml"

VALID_ORDER = [["I | WA", "A"]]
OVERLAPPING_ORDER = [["I", "I | WA", "A"]]


def _spec(order: list[list[str]], how: str) -> Spec:
    """Makes a spec whose Buffer has the given tensor order options.

    Args:
        order: The tensor order options.
        how: "yaml" to put them in the YAML, "constructor" to build a new
            ``arch.Tensors`` with them, or "assignment" to assign them to the parsed
            spec's ``tensors``.

    Returns:
        The spec.
    """
    if how == "yaml":
        return Spec.from_yaml(
            ARCH, WORKLOAD, jinja_parse_data={"ORDER": json.dumps(order)}
        )
    spec = Spec.from_yaml(ARCH, WORKLOAD)
    if how == "constructor":
        spec.arch["Buffer"].tensors = arch.Tensors(
            keep="All", tensor_order_options=order
        )
    elif how == "assignment":
        spec.arch["Buffer"].tensors.tensor_order_options = order
    else:
        raise ValueError(f"Unknown way to set the order: {how}")
    return spec


def _evaluated_order(spec: Spec) -> list[list[set[str]]]:
    """Returns Buffer's evaluated tensor order options as plain sets."""
    evaluated = spec._spec_eval_expressions(einsum_name="Scale")
    options = evaluated.arch["Buffer"].tensors.tensor_order_options
    for option in options:
        for entry in option:
            assert isinstance(entry, InvertibleSet), f"{entry!r} was not evaluated"
    return [[set(entry) for entry in option] for option in options]


class TestTensorOrderOptionsFromPython(unittest.TestCase):
    WAYS = ("yaml", "constructor", "assignment")

    def test_every_way_evaluates_to_the_same_sets(self):
        for how in self.WAYS:
            with self.subTest(how=how):
                self.assertEqual(
                    _evaluated_order(_spec(VALID_ORDER, how)), [[{"I", "WA"}, {"A"}]]
                )

    def test_multi_character_names_are_not_split(self):
        for how in self.WAYS:
            with self.subTest(how=how):
                self.assertEqual(
                    _evaluated_order(_spec([["WA", "I"]], how)), [[{"WA"}, {"I"}]]
                )

    def test_overlapping_entries_are_rejected(self):
        # Checked at evaluation: the mapper catches this ValueError when it tries each
        # architecture configuration and reports that there are no pmappings.
        for how in self.WAYS:
            with self.subTest(how=how):
                with self.assertRaisesRegex(ValueError, "Intersecting entries"):
                    _spec(OVERLAPPING_ORDER, how)._spec_eval_expressions(
                        einsum_name="Scale"
                    )

    def test_every_way_gives_the_same_mapping(self):
        results = {
            how: map_workload_to_arch(_spec(VALID_ORDER, how), print_progress=False)
            for how in self.WAYS
        }
        for how, result in results.items():
            with self.subTest(how=how):
                self.assertEqual(len(result), 1)
                self.assertEqual(
                    float(result.energy()), float(results["yaml"].energy())
                )
                self.assertEqual(
                    float(result.latency()), float(results["yaml"].latency())
                )

    def test_assigned_evaluated_order_is_kept(self):
        # Assigning options that were already evaluated gives the same sets back.
        evaluated = _spec(VALID_ORDER, "yaml")._spec_eval_expressions(
            einsum_name="Scale"
        )
        already_evaluated = evaluated.arch["Buffer"].tensors.tensor_order_options
        spec = Spec.from_yaml(ARCH, WORKLOAD)
        spec.arch["Buffer"].tensors.tensor_order_options = already_evaluated
        self.assertEqual(_evaluated_order(spec), [[{"I", "WA"}, {"A"}]])

    def test_assigned_list_is_not_changed(self):
        # Evaluation works on a copy, so the caller's list is left as it was.
        order = [["I | WA", "A"]]
        spec = _spec(order, "assignment")
        spec._spec_eval_expressions(einsum_name="Scale")
        self.assertIs(spec.arch["Buffer"].tensors.tensor_order_options, order)
        self.assertEqual(order, [["I | WA", "A"]])


if __name__ == "__main__":
    unittest.main()
