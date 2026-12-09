import json
import shutil
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from sgar_mvp.main import load_config
from sgar_mvp.scripts import sync_default_model_profile
from sgar_mvp.src.model_accounting import (
    BudgetControlError,
    ModelPrice,
    ModelPricingCatalog,
    RunCostLedger,
    load_model_cost_policy,
)


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "sgar_mvp/config/model_cost_policy.json"


def _sync_profile(tmp_path, config_path, monkeypatch):
    monkeypatch.setattr(sync_default_model_profile, "ROOT", tmp_path)
    monkeypatch.setattr(sync_default_model_profile, "CONFIG_PATH", config_path)
    for name, source in (
        ("PROFILE_PATH", "sgar_mvp/config/model_profile.json"),
        ("POLICY_PATH", "sgar_mvp/config/control_role_policy.json"),
    ):
        target = tmp_path / Path(source).name
        shutil.copyfile(ROOT / source, target)
        monkeypatch.setattr(sync_default_model_profile, name, target)
    retrieval = json.loads((ROOT / "configs/retrieval_policy.example.json").read_text(encoding="utf-8"))
    test_hash = "a" * 64
    retrieval.update(
        policy_version="retrieval-policy-v7-local-test",
        embedding_candidate_id="test-embedding",
        embedding_runtime_identity_sha256=test_hash,
        index_meta_sha256=test_hash,
        index_build_manifest_sha256=test_hash,
        prompt_registry_sha256=test_hash,
        profiler_prompt_sha256=test_hash,
        profiler_schema_sha256=test_hash,
        control_role_policy_sha256=test_hash,
        control_provider_probe_receipt_sha256=test_hash,
    )
    retrieval["hyde"].update(response_mode="native_strict_schema", provider_capability_sha256=test_hash)
    retrieval_path = tmp_path / "retrieval_policy.json"
    retrieval_path.write_text(json.dumps(retrieval), encoding="utf-8")
    monkeypatch.setattr(sync_default_model_profile, "RETRIEVAL_PATH", retrieval_path)
    monkeypatch.setattr(sys, "argv", ["sync_default_model_profile"])
    assert sync_default_model_profile.main() == 0
    monkeypatch.setattr(sys, "argv", ["sync_default_model_profile", "--check"])
    assert sync_default_model_profile.main() == 0


@pytest.mark.parametrize("sync_profile", [False, True])
def test_local_cost_control_keeps_the_budget_boundary(tmp_path, monkeypatch, sync_profile):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"llm_settings":{"temperature":0.25,"cost_control":'
        '{"mode":"stop_after_limit","warning_usd":0.100000000000000005,'
        '"limit_usd":0.100000000000000006}}}',
        encoding="utf-8",
    )
    if sync_profile:
        _sync_profile(tmp_path, config_path, monkeypatch)

    llm_settings = load_config(str(config_path), resolve_secrets=False)["llm_settings"]
    assert type(llm_settings["temperature"]) is float
    policy = load_model_cost_policy(POLICY_PATH, local_cost_control=llm_settings["cost_control"])
    source_hash = "a" * 64
    price = ModelPrice(
        resource_id="model.test.v1", api_model_id="test-model", provider="test",
        input_per_m="1", cache_per_m="0", output_per_m="1",
        source_manifest_sha256=source_hash,
    )
    ledger = RunCostLedger(
        catalog=ModelPricingCatalog([price], resource_pool_sha256=source_hash),
        policy=policy, output_dir=tmp_path / "run",
    )

    for expected_spend, reached in ((Decimal("0.1"), False), (Decimal("0.2"), True)):
        attempt = ledger.start_call(
            context=ledger.new_operation(stage="planner_decompose"),
            model_ref=price.api_model_id, request_sha256="b" * 64,
        )
        ledger.finish_call(
            attempt, response_received=True,
            usage={"prompt_tokens": 100_000, "completion_tokens": 0, "total_tokens": 100_000},
        )
        assert ledger.current_spend_decimal == expected_spend
        status = ledger.summary()["budget_status"]
        assert status["warning_emitted"] is reached
        assert status["limit_reached"] is reached

    assert policy.warning_usd == Decimal("0.100000000000000005")
    assert policy.limit_usd == Decimal("0.100000000000000006")
    with pytest.raises(BudgetControlError, match="next call is blocked"):
        ledger.start_call(
            context=ledger.new_operation(stage="planner_decompose"),
            model_ref=price.api_model_id, request_sha256="b" * 64,
        )
    ledger.close()


def test_default_policy_and_normal_float_overrides(tmp_path):
    config_path = tmp_path / "config.json"
    config = {"llm_settings": {}}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    llm_settings = load_config(str(config_path), resolve_secrets=False)["llm_settings"]
    policy = load_model_cost_policy(POLICY_PATH, local_cost_control=llm_settings.get("cost_control"))
    assert policy.mode == "monitor"
    assert policy.warning_usd == policy.limit_usd == Decimal("10")

    config["llm_settings"]["cost_control"] = {"warning_usd": 0.1, "limit_usd": 0.25}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    overrides = load_config(str(config_path), resolve_secrets=False)["llm_settings"]["cost_control"]
    assert type(overrides["warning_usd"]) is type(overrides["limit_usd"]) is float
    policy = load_model_cost_policy(POLICY_PATH, local_cost_control=overrides)
    assert policy.warning_usd == Decimal("0.1")
    assert policy.limit_usd == Decimal("0.25")
