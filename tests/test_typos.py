"""Tests for the deterministic typo generator."""

from __future__ import annotations

import random

from skumatch.typos import inject_typos, toggle_unit_spacing


def test_same_seed_same_output() -> None:
    s = "Sony WH-1000XM3 Wireless Noise Cancelling Headphones"
    a = inject_typos(s, random.Random(42), n_edits=3)
    b = inject_typos(s, random.Random(42), n_edits=3)
    assert a == b


def test_different_seeds_can_differ() -> None:
    s = "Gigabyte GeForce RTX 3090 EAGLE OC 24GB"
    outs = {inject_typos(s, random.Random(seed), n_edits=2) for seed in range(8)}
    assert len(outs) > 1


def test_edits_change_a_long_string() -> None:
    s = "Life Extension Super Ubiquinol CoQ10 200mg 30 softgels"
    assert inject_typos(s, random.Random(1), n_edits=3) != s


def test_zero_edits_is_identity() -> None:
    s = "Instahut Gazebo 3x6m"
    assert inject_typos(s, random.Random(1), n_edits=0) == s


def test_toggle_unit_spacing_is_an_involution() -> None:
    assert toggle_unit_spacing("SanDisk Cruzer 64GB") == "SanDisk Cruzer 64 GB"
    assert toggle_unit_spacing("SanDisk Cruzer 64 GB") == "SanDisk Cruzer 64GB"


def test_toggle_unit_spacing_handles_several_units() -> None:
    assert toggle_unit_spacing("16GB RAM 250 ml bottle 5inch") == "16 GB RAM 250ml bottle 5 inch"
