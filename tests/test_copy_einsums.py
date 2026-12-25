"""Analytical tests for copy Einsums (issue #36).

The architecture in ``input_files/copy_two_memories.arch.yaml`` has per-bit costs

- MainMemory: read 3, write 5, unlimited throughput
- Buffer: read 1, write 4, 8 bits per cycle
- MAC: 7 per compute, one compute per cycle

so every expected value below is worked out by hand from the payload size. A copy
moves the source tensor to the destination's memory: it reads the payload once where
the source is stored, writes it once where the destination is stored, and does no
compute.
"""

import unittest
from collections import defaultdict
from pathlib import Path

from accelforge.frontend.spec import Spec
from accelforge.mapper.FFM.main import map_workload_to_arch
from accelforge.mapper.FFM.mappings import Mappings

try:
    from .paths import CURRENT_DIR
except ImportError:
    from paths import CURRENT_DIR

INPUT_FILES = CURRENT_DIR / "input_files"
ARCH = INPUT_FILES / "copy_two_memories.arch.yaml"
COPY_WORKLOAD = INPUT_FILES / "copy.workload.yaml"
PRODUCE_PERSIST_CONSUME_WORKLOAD = INPUT_FILES / "produce_persist_consume.workload.yaml"


def _map(
    workload: Path, main_memory_keep: str, buffer_keep: str, **jinja_parse_data: int
) -> Mappings:
    """Maps a workload with each tensor pinned to one memory.

    Args:
        workload: Path to the workload YAML.
        main_memory_keep: Set expression of tensors that MainMemory must keep.
        buffer_keep: Set expression of tensors that Buffer must keep.
        **jinja_parse_data: Values for the workload template.

    Returns:
        The mapper result.
    """
    spec = Spec.from_yaml(ARCH, workload, jinja_parse_data=jinja_parse_data)
    for name, keep in (("MainMemory", main_memory_keep), ("Buffer", buffer_keep)):
        spec.arch[name].tensors.keep = keep
        spec.arch[name].tensors.may_keep = "Nothing"
    return map_workload_to_arch(spec, print_progress=False)


def _actions(result: Mappings, einsum: str) -> dict[tuple[str, str], float]:
    """Sums the nonzero action counts of one Einsum over tensors.

    The tests compare totals per component and action, so they do not depend on
    which tensor name a copy's accesses are reported under.

    Args:
        result: The mapper result. It must hold one mapping.
        einsum: The Einsum whose actions are summed.

    Returns:
        A dictionary from (component, action) to the action count.
    """
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for column in result.data.columns:
        parts = column.split("<SEP>")
        if len(parts) != 5 or parts[0] != einsum or parts[1] != "action":
            continue
        totals[(parts[2], parts[4])] += float(result.data[column].iloc[0])
    return {k: v for k, v in totals.items() if v}


class TestCopyDirection(unittest.TestCase):
    """A copy reads where the source is and writes where the destination is."""

    def test_destination_below_source(self):
        # Src in MainMemory, Dst in Buffer. 8 values of 8 bits are 64 bits.
        result = _map(COPY_WORKLOAD, main_memory_keep="Src", buffer_keep="Dst")
        self.assertEqual(len(result), 1)
        self.assertEqual(
            _actions(result, "Copy"),
            {("MainMemory", "read"): 64, ("Buffer", "write"): 64},
        )
        # 64 * 3 + 64 * 4
        self.assertEqual(float(result.energy()), 448)
        # 64 bits at 8 bits per cycle in Buffer
        self.assertEqual(float(result.latency()), 8)

    def test_destination_above_source(self):
        # Src in Buffer, Dst in MainMemory.
        result = _map(COPY_WORKLOAD, main_memory_keep="Dst", buffer_keep="Src")
        self.assertEqual(len(result), 1)
        self.assertEqual(
            _actions(result, "Copy"),
            {("Buffer", "read"): 64, ("MainMemory", "write"): 64},
        )
        # 64 * 1 + 64 * 5
        self.assertEqual(float(result.energy()), 384)
        self.assertEqual(float(result.latency()), 8)

    def test_same_memory_is_a_no_op(self):
        # The workload docs say a copy to the same location is a no-op.
        for main_memory_keep, buffer_keep in (("All", "Nothing"), ("Nothing", "All")):
            with self.subTest(main_memory_keep=main_memory_keep):
                result = _map(
                    COPY_WORKLOAD,
                    main_memory_keep=main_memory_keep,
                    buffer_keep=buffer_keep,
                )
                self.assertEqual(_actions(result, "Copy"), {})
                self.assertEqual(float(result.energy()), 0)
                self.assertEqual(float(result.latency()), 0)


class TestCopyScaling(unittest.TestCase):
    """Doubling the payload doubles the copied bits, energy and latency."""

    def _assert_doubled(self, result: Mappings):
        self.assertEqual(
            _actions(result, "Copy"),
            {("MainMemory", "read"): 128, ("Buffer", "write"): 128},
        )
        self.assertEqual(float(result.energy()), 2 * 448)
        self.assertEqual(float(result.latency()), 2 * 8)

    def test_twice_the_elements(self):
        self._assert_doubled(
            _map(COPY_WORKLOAD, main_memory_keep="Src", buffer_keep="Dst", N=16)
        )

    def test_twice_the_bits_per_value(self):
        self._assert_doubled(
            _map(
                COPY_WORKLOAD,
                main_memory_keep="Src",
                buffer_keep="Dst",
                BITS_PER_VALUE=16,
            )
        )


class TestPersistenceCopy(unittest.TestCase):
    """A copy that persists an intermediate adds only its own transfer.

    ``Produce`` writes A to Buffer, ``Persist`` copies A to B in MainMemory and
    ``Consume`` reads B from MainMemory. Each tensor has 8 values of 8 bits.
    """

    @classmethod
    def setUpClass(cls):
        cls.result = _map(
            PRODUCE_PERSIST_CONSUME_WORKLOAD, main_memory_keep="~A", buffer_keep="A"
        )

    def test_one_mapping(self):
        self.assertEqual(len(self.result), 1)

    def test_producer_and_consumer_keep_their_compute(self):
        self.assertEqual(
            _actions(self.result, "Produce"),
            {
                ("MainMemory", "read"): 128,
                ("Buffer", "write"): 64,
                ("MAC", "compute"): 8,
            },
        )
        self.assertEqual(
            _actions(self.result, "Consume"),
            {
                ("MainMemory", "read"): 128,
                ("MainMemory", "write"): 64,
                ("MAC", "compute"): 8,
            },
        )

    def test_copy_only_moves_the_payload(self):
        self.assertEqual(
            _actions(self.result, "Persist"),
            {("Buffer", "read"): 64, ("MainMemory", "write"): 64},
        )

    def test_total_energy_and_latency(self):
        produce = 128 * 3 + 64 * 4 + 8 * 7
        persist = 64 * 1 + 64 * 5
        consume = 128 * 3 + 64 * 5 + 8 * 7
        self.assertEqual(float(self.result.energy()), produce + persist + consume)
        # Each of the three Einsums takes 8 cycles: 8 computes at one per cycle, or
        # 64 bits through Buffer at 8 bits per cycle.
        self.assertEqual(float(self.result.latency()), 3 * 8)


if __name__ == "__main__":
    unittest.main()
