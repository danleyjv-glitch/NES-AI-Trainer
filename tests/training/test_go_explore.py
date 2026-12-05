from computer_agent.training.go_explore import CellArchive


def test_new_cell_is_stored_and_better_route_replaces_it():
    arc = CellArchive()
    assert arc.update(b"a", bytes([1, 2, 3]), score=0.0)
    assert not arc.update(b"a", bytes([1, 2, 3, 4]), score=0.0)  # longer, same score
    assert arc.update(b"a", bytes([1, 2]), score=0.0)  # shorter
    assert arc.update(b"a", bytes([9] * 10), score=1.0)  # higher score beats shorter
    rec = arc.cells[b"a"]
    assert rec.score == 1.0 and rec.length == 10 and rec.times_seen == 4


def test_trajectories_over_limit_are_not_stored():
    arc = CellArchive(max_trajectory=5)
    assert not arc.update(b"far", bytes(6), 0.0)
    assert len(arc) == 0


def test_selection_prefers_rarely_chosen_cells():
    arc = CellArchive(seed=0)
    arc.update(b"old", b"\x01", 0.0)
    arc.update(b"new", b"\x02", 0.0)
    arc.cells[b"old"].times_chosen = 100
    arc.cells[b"old"].times_seen = 100
    arc.cells[b"old"].times_chosen_since_improved = 100
    picks = [arc.select()[0] for _ in range(200)]
    assert picks.count(b"new") > picks.count(b"old")


def test_empty_archive_selects_nothing():
    assert CellArchive().select() is None


def test_save_load(tmp_path):
    arc = CellArchive()
    arc.update(b"x", b"\x03\x04", 2.0)
    arc.save(tmp_path / "a.pkl")
    other = CellArchive()
    assert other.load(tmp_path / "a.pkl")
    assert other.best().trajectory == b"\x03\x04"
