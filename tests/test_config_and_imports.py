import os
import numpy as np

from src.config import load_config
from src.features.fusion import BASE_FUSED_DIM, FINAL_FUSED_DIM, FORENSIC_DIM, SEMANTIC_DIM, TEMPORAL_DIM
from src.preprocessing.storage import get_storage_paths, is_cache_stale, validate_cached_npy


def test_core_modules_import_cleanly():
    import src.api.app  # noqa: F401
    import src.api.inference  # noqa: F401
    import src.data.metadata  # noqa: F401
    import src.data.registry  # noqa: F401
    import src.data.validate  # noqa: F401
    import src.features.forensic_extractor  # noqa: F401
    import src.features.fusion  # noqa: F401
    import src.features.semantic_extractor  # noqa: F401
    import src.features.temporal_extractor  # noqa: F401
    import src.modeling.checkpoint_loader  # noqa: F401
    import src.modeling.evaluate_robustness  # noqa: F401
    import src.modeling.evaluation_utils  # noqa: F401
    import src.modeling.run_ablation  # noqa: F401
    import src.modeling.test_fusion  # noqa: F401
    import src.preprocessing.optical_flow  # noqa: F401
    import src.preprocessing.storage  # noqa: F401


def test_config_consistency_and_dimensions():
    cfg = load_config()
    assert cfg["models"]["semantic"]["weights_path"] == "saved_models/semantic_checkpoint.pth"
    assert cfg["models"]["temporal"]["weights_path"] == "saved_models/temporal_checkpoint.pth"
    assert cfg["models"]["temporal"]["lstm_num_layers"] == 1
    assert cfg["models"]["temporal"]["bidirectional"] is False
    assert cfg["models"]["fusion"]["expected_base_dim"] == BASE_FUSED_DIM == 575
    assert cfg["models"]["fusion"]["expected_fused_dim"] == FINAL_FUSED_DIM == 576
    assert cfg["models"]["forensic"]["total_dim"] == FORENSIC_DIM == 63
    assert SEMANTIC_DIM + TEMPORAL_DIM + FORENSIC_DIM == 575
    assert cfg["datasets"]["dfd"] is True
    assert cfg["datasets"]["dfdc"] is False


def test_storage_paths_and_cache_validation(tmp_path):
    paths = get_storage_paths(root=str(tmp_path))
    assert paths["semantic_checkpoint"].endswith(os.path.join("saved_models", "semantic_checkpoint.pth"))
    assert paths["optical_flow_cache_dir"].endswith(os.path.join("data", "processed", "optical_flow"))

    npy_path = tmp_path / "sample.npy"
    np.save(npy_path, np.zeros((63,), dtype=np.float32))
    ok, reason = validate_cached_npy(str(npy_path), expected_shape=(63,))
    assert ok and reason == "ok"

    bad_shape, reason_shape = validate_cached_npy(str(npy_path), expected_shape=(64,))
    assert not bad_shape and reason_shape.startswith("unexpected_shape")

    np.save(npy_path, np.array([np.nan] * 63, dtype=np.float32))
    bad_nan, reason_nan = validate_cached_npy(str(npy_path), expected_shape=(63,))
    assert not bad_nan and reason_nan == "non_finite"

    corrupt_path = tmp_path / "corrupt.npy"
    corrupt_path.write_bytes(b"not a valid npy")
    bad_corrupt, reason_corrupt = validate_cached_npy(str(corrupt_path))
    assert not bad_corrupt and reason_corrupt.startswith("corrupt:")

    src_file = tmp_path / "source.mp4"
    src_file.write_bytes(b"123")
    assert is_cache_stale(str(tmp_path / "missing.npy"), str(src_file)) is True
