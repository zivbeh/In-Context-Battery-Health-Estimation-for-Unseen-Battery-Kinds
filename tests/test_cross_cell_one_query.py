"""Regression checks for physical-cell separation, donor sampling, and query matching."""

from pathlib import Path

import numpy as np
import pandas as pd


def test_donor_choices_enforce_cell_roles_and_ignore_query_age(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_cross_cell_one_query import assign_folds, donor_assignments

    cells = [f"cell-{i:02}" for i in range(14)]
    folds = assign_folds("kind", cells, 101)
    assert folds == assign_folds("kind", reversed(cells), 101)
    assert sorted(np.bincount(list(folds.values()))) == [4, 5, 5]
    for cell in cells:
        choices = donor_assignments("kind", cell, "new_kind_test", 8, set(), folds, 101)
        assert choices.shape == (8, 3)
        assert len(set(choices[0])) == 3
        assert all(folds[donor] != folds[cell] for donor in choices[0])
        np.testing.assert_array_equal(choices, np.tile(choices[0], (8, 1)))
    train = donor_assignments("kind", cells[0], "train", 407, cells, {}, 101)
    donors, counts = np.unique(train, return_counts=True)
    assert set(donors) == set(cells[1:])
    assert counts.max() - counts.min() <= 1
    np.testing.assert_array_equal(train, donor_assignments("kind", cells[0], "train", 407, cells[::-1], {}, 101))
    # In contrast to cyclic or chronological schedules, the two halves interleave all donors.
    assert set(train[:203, 0]) == set(train[203:, 0]) == set(cells[1:])


def test_pack_uses_one_archived_donor_and_preserves_every_held_out_query(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from battery_icl.clips import time_grid
    from expand_one_query_archives import digest
    from prepare_cross_cell_one_query import build_pack

    reference, output = tmp_path / "reference", tmp_path / "output"
    reference.mkdir()
    output.mkdir()
    cells = np.array([f"c{i}" for i in range(6)])
    ids = np.repeat(cells, 24)
    times = np.tile(np.cumsum(np.arange(1, 25)) * 1800, len(cells))
    rows = np.arange(len(ids), dtype=np.int32)
    signals = np.broadcast_to(rows[:, None, None], (len(ids), 2, 180)).astype("f4")
    health = 1.0 - rows.astype("f4") / 300
    source = tmp_path / "kind.npz"
    np.savez_compressed(source, clips=signals, cell=ids, time_s=times, health=health)
    q = rows.reshape(len(cells), 24)[:, -2:].reshape(-1)
    x = np.zeros((len(q), 21, 12), np.float32)
    x[:, -1] = q[:, None]
    path = reference / "external.npz"
    np.savez_compressed(path, dataset=np.repeat("kind", len(q)), cell=ids[q], shots=np.repeat(20, len(q)),
                        target=health[q], split=np.repeat("new_kind_test", len(q)), query_index=q,
                        features=x, query_time_s=times[q], is_final=q % 24 == 23)
    inventory = pd.DataFrame(dict(dataset="kind", cell=cells, split="new_kind_test",
                                  selected_queries=2, pack="external"))
    manifest = {"packs": {"external": {"sha256": digest(path)}},
                "sources": {"kind": {"sha256": digest(source), "path": str(source)}}}
    build_pack("external", reference, manifest, inventory, tmp_path, output, 17, [], {})
    with np.load(output / "external.npz") as archive:
        arrays = dict(archive)
    for draw in range(3):
        m = arrays["donor_draw"] == draw
        np.testing.assert_array_equal(arrays["query_index"][m], q)
        np.testing.assert_array_equal(arrays["target"][m], health[q])
        np.testing.assert_array_equal(arrays["features"][m, -1], x[:, -1])
    s = arrays["support_indices"]
    np.testing.assert_array_equal(arrays["support_health"], health[s])
    np.testing.assert_array_equal(arrays["features"][:, :20, 0], s)
    np.testing.assert_array_equal(ids[s], np.tile(arrays["donor_cell"][:, None], (1, 20)))
    assert (arrays["donor_cell"] != arrays["cell"]).all()
    assert (np.diff(times[s], axis=1) > 0).all()
    assert (s[:, 0] % 24 == 0).all() and (s[:, -1] % 24 == 23).all()
    for donor in np.unique(arrays["donor_cell"]):
        donor_history = s[arrays["donor_cell"] == donor]
        expected = time_grid(rows[ids == donor], times, 20)
        np.testing.assert_array_equal(donor_history, np.tile(expected, (len(donor_history), 1)))
    folds = dict(zip(arrays["cell"], arrays["target_fold"]))
    assert all(folds[cell] != folds[donor] for cell, donor in zip(arrays["cell"], arrays["donor_cell"]))
