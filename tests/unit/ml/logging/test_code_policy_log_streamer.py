"""Code policy log streamer paths match the backend generate prefix."""

from pathlib import Path
from unittest.mock import Mock

from neuracore.ml.logging.code_policy_log_streamer import CodePolicyLogStreamer


def test_code_policy_streamer_uploads_generate_chunks(tmp_path: Path) -> None:
    streamer = CodePolicyLogStreamer(
        storage_handler=Mock(log_to_cloud=True),
        output_dir=tmp_path,
    )

    assert streamer._log_path == tmp_path / "generate.log"
    assert streamer._chunk_remote_path(1) == "logs/generate/chunk-000001.log"
    assert streamer._index_remote_path() == "logs/generate/index.json"
