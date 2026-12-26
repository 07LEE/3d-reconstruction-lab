import sys
import types

from src.sfm.sparse_outputs import build_sfm_info, images_sha256, largest_model, model_metrics


def fake_pycolmap(monkeypatch, counts):
    """pycolmap stand-in whose Reconstruction reads its registered image count from `counts` by path."""

    class Reconstruction:
        def __init__(self, path):
            if path not in counts:
                raise ValueError(f"no model at {path}")
            self.n = counts[path]

        def num_reg_images(self):
            return self.n

    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=Reconstruction))


def make_sfm_dir(tmp_path, submodels):
    sfm = tmp_path / "sfm"
    for name in submodels:
        (sfm / "models" / name).mkdir(parents=True)
    return sfm


def test_root_wins_when_largest(tmp_path, monkeypatch):
    sfm = make_sfm_dir(tmp_path, ["0", "1"])
    fake_pycolmap(monkeypatch, {str(sfm): 50, str(sfm / "models" / "0"): 50, str(sfm / "models" / "1"): 10})
    assert largest_model(sfm) == (sfm, 50)


def test_larger_submodel_is_chosen(tmp_path, monkeypatch):
    sfm = make_sfm_dir(tmp_path, ["0", "1"])
    fake_pycolmap(monkeypatch, {str(sfm): 20, str(sfm / "models" / "1"): 80})
    assert largest_model(sfm) == (sfm / "models" / "1", 80)


def test_no_loadable_model_returns_none(tmp_path, monkeypatch):
    sfm = make_sfm_dir(tmp_path, [])
    fake_pycolmap(monkeypatch, {})
    assert largest_model(sfm) is None


def test_sfm_info_counts_images_per_video(tmp_path, monkeypatch):
    monkeypatch.delenv("CAMERA_MODEL", raising=False)
    monkeypatch.setenv("CAMERA_MODE", "PER_FOLDER")
    for name in ["a_0001.jpg", "a_0002.JPG", "b_0001.png", "123.jpg", "notes.txt"]:
        (tmp_path / name).touch()
    info = build_sfm_info(tmp_path, "hloc", "sequential", "100", "auto")
    assert info["num_images_total"] == 4
    assert info["video_prefixes"] == {"single": 1, "a": 2, "b": 1}
    assert info["overlap"] == 100
    assert info["retrieval_k"] == "auto"
    assert info["camera_model"] == "SIMPLE_RADIAL"
    assert info["camera_mode"] == "PER_FOLDER"


def test_sfm_info_without_image_dir(tmp_path):
    info = build_sfm_info(tmp_path / "missing", "vggt", "", "", "")
    assert info["num_images_total"] == 0
    assert info["video_prefixes"] == {}
    assert info["images_sha256"] is None


def test_images_hash_follows_names_and_contents(tmp_path):
    (tmp_path / "cam0").mkdir()
    image = tmp_path / "cam0" / "0001.jpg"
    image.write_bytes(b"a")
    first = images_sha256(tmp_path)

    (tmp_path / "notes.txt").write_text("ignored")
    assert images_sha256(tmp_path) == first
    image.write_bytes(b"b")
    changed = images_sha256(tmp_path)
    assert changed != first
    image.rename(image.with_name("0002.jpg"))
    assert images_sha256(tmp_path) != changed


def test_model_metrics_include_the_registration_rate(tmp_path, monkeypatch):
    model = types.SimpleNamespace(num_reg_images=lambda: 3, num_points3D=lambda: 100, compute_mean_reprojection_error=lambda: 0.123456)
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=lambda path: model))
    expected = {"registered_images": 3, "sparse_points": 100, "mean_reprojection_error": 0.1235}
    assert model_metrics(tmp_path) == expected

    (tmp_path / "sfm_info.json").write_text('{"num_images_total": 4}')
    assert model_metrics(tmp_path) == {**expected, "registration_rate": 0.75}
