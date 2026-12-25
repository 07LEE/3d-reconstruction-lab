import pytest

from src.sfm.check_images import find_problems

Image = pytest.importorskip("PIL.Image")


def save(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path)


def test_matching_images_pass(tmp_path):
    save(tmp_path / "0001.jpg", (8, 6))
    save(tmp_path / "0002.png", (8, 6))
    assert find_problems(tmp_path, "SINGLE") == []


def test_broken_and_truncated_images_are_reported(tmp_path):
    save(tmp_path / "ok.jpg", (64, 64))
    (tmp_path / "cut.jpg").write_bytes((tmp_path / "ok.jpg").read_bytes()[:-100])
    (tmp_path / "junk.png").write_bytes(b"not an image")
    problems = find_problems(tmp_path, "SINGLE")
    assert [p.split()[1] for p in problems] == ["cut.jpg", "junk.png"]


def test_resolution_rule_follows_camera_mode(tmp_path):
    save(tmp_path / "a" / "1.jpg", (8, 6))
    save(tmp_path / "b" / "1.jpg", (6, 8))
    assert len(find_problems(tmp_path, "SINGLE")) == 1
    assert find_problems(tmp_path, "PER_FOLDER") == []
    assert find_problems(tmp_path, "AUTO") == []
