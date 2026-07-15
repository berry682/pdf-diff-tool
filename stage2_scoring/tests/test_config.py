"""Tests for stage2_scoring.config.

Focus: the API client block is separated for Stage-3 reuse, and the config
snapshot embedded in a ScoringResult never leaks the API key (it stores only the
*name* of the env var that holds the key).
"""

from __future__ import annotations

import dataclasses
import json

from stage2_scoring.config import ApiClientConfig, ScoringConfig


def _walk_values(obj):
    """Yield every scalar value in a nested dict/list structure."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_values(v)
    else:
        yield obj


class TestApiBlockSeparation:
    def test_api_is_a_reusable_subconfig(self) -> None:
        cfg = ScoringConfig()
        assert isinstance(cfg.api, ApiClientConfig)
        # The shared client settings live on the sub-config Stage 3 can reuse.
        assert hasattr(cfg.api, "api_base_url")
        assert hasattr(cfg.api, "api_key_env_var")
        assert hasattr(cfg.api, "request_timeout")
        assert hasattr(cfg.api, "max_retries")
        # Embedding-specific settings live on ScoringConfig.
        assert hasattr(cfg, "embedding_model")
        assert hasattr(cfg, "embedding_batch_size")
        assert hasattr(cfg, "embedding_cache_dir")

    def test_local_model_fields_removed(self) -> None:
        cfg = ScoringConfig()
        assert not hasattr(cfg, "embedder_model")
        assert not hasattr(cfg, "embedder_normalize")


class TestSnapshotHasNoSecret:
    SECRET = "sk-super-secret-value-should-never-appear"

    def test_snapshot_stores_env_var_name_not_key(self, monkeypatch) -> None:
        # Even with a real key set in the environment, the snapshot must not
        # contain it — only the name of the variable.
        monkeypatch.setenv("LLM_API_KEY", self.SECRET)
        cfg = ScoringConfig()
        snapshot = dataclasses.asdict(cfg)

        # The env var *name* is recorded...
        assert snapshot["api"]["api_key_env_var"] == "LLM_API_KEY"
        # ...but the secret value appears nowhere in the snapshot, even nested.
        assert self.SECRET not in list(_walk_values(snapshot))
        # And it survives JSON serialization (the ScoringResult on-disk form)
        # without leaking either.
        assert self.SECRET not in json.dumps(snapshot)

    def test_no_field_named_like_a_key(self) -> None:
        snapshot = dataclasses.asdict(ScoringConfig())
        api_keys = set(snapshot["api"].keys())
        # No raw key/secret field exists to accidentally populate.
        assert "api_key" not in api_keys
        assert "key" not in api_keys
        assert "secret" not in api_keys
