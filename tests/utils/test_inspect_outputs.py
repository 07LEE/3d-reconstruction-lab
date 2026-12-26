from src.utils.inspect_outputs import inspect_workspace_outputs


def test_each_named_run_is_listed_as_its_own_entry(tmp_path):
    sparse = tmp_path / "data" / "room" / "sparse" / "hloc"
    sparse.mkdir(parents=True)
    (sparse / "points3D.bin").write_bytes(b"0")
    for folder in ("outputs/room", "outputs/runs/a/room", "outputs/runs/b/room"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "point_cloud.ply").write_bytes(b"ply")

    found = inspect_workspace_outputs(tmp_path)

    assert list(found) == ["room", "runs/a/room", "runs/b/room"]
    assert [len(items) for items in found.values()] == [2, 1, 1]
    assert (tmp_path / "outputs" / "runs" / "a" / "room" / "summary.md").is_file()
