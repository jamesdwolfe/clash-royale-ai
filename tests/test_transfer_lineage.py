import pytest

from royale import store
from royale.multideck_data import dataset_dir
from royale.multideck_learning import Config, validate_initialization


def test_cross_dataset_initialization_requires_unchanged_audited_parent():
    parent_dir, child_dir = dataset_dir("parent"), dataset_dir("child")
    store.atomic_json(parent_dir / "manifest.json", {"id": "parent"})
    parent_hash = store.sha256(parent_dir / "manifest.json")
    child = {"vocabulary": {"<pad>": 0},
             "parent_dataset": {"id": "parent", "sha256": parent_hash, "splits_verified": True}}
    store.atomic_json(child_dir / "manifest.json", child)
    store.atomic_json(child_dir / "lineage-audit.json",
                      {"status": "PASS", "parent_manifest_sha256": parent_hash})
    parent = {"config": {"dataset_id": "parent", "hidden": 64},
              "dataset_manifest_sha256": parent_hash, "vocabulary": child["vocabulary"]}
    config = Config(dataset_id="child", hidden=64, device="cpu")
    with pytest.raises(ValueError, match="split lineage"):
        validate_initialization(config, child, parent)
    config.allow_parent_initialize = True
    validate_initialization(config, child, parent)
    store.atomic_json(parent_dir / "manifest.json", {"id": "modified"})
    with pytest.raises(ValueError, match="split lineage"):
        validate_initialization(config, child, parent)


def test_same_dataset_initialization_rejects_changed_manifest():
    directory = dataset_dir("same")
    store.atomic_json(directory / "manifest.json", {"id": "same"})
    manifest = {"vocabulary": {"<pad>": 0}}
    parent = {"config": {"dataset_id": "same", "hidden": 64},
              "dataset_manifest_sha256": "incorrect", "vocabulary": manifest["vocabulary"]}
    with pytest.raises(ValueError, match="changed"):
        validate_initialization(Config(dataset_id="same", hidden=64, device="cpu"), manifest, parent)
