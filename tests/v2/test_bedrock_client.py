"""Provider-specific tests for Bedrock v2 client factory."""

from __future__ import annotations

import pytest

from instructor import Mode


def test_from_provider_constructs_real_bedrock_sdk_client_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("boto3")
    from botocore.client import BaseClient

    from instructor import AsyncInstructor, from_bedrock, from_provider

    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "environment-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "environment-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-2")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    wrapped = from_provider(
        "bedrock/anthropic.claude-test",
        async_client=True,
        region="us-west-2",
        aws_access_key_id="explicit-access",
        aws_secret_access_key="explicit-secret",
    )

    assert isinstance(wrapped, AsyncInstructor)
    assert isinstance(wrapped.client, BaseClient)
    assert wrapped.client.meta.service_model.service_name == "bedrock-runtime"
    assert wrapped.client.meta.region_name == "us-west-2"
    assert wrapped.mode is Mode.TOOLS
    assert from_bedrock(wrapped.client).mode is Mode.TOOLS
    assert from_bedrock(wrapped.client, model="amazon.nova-pro-v1:0").mode is Mode.MD_JSON
    assert from_bedrock(wrapped.client, Mode.TOOLS, model="amazon.nova-pro-v1:0").mode is Mode.TOOLS
    credentials = wrapped.client._request_signer._credentials
    assert credentials.access_key == "explicit-access"
    assert credentials.secret_key == "explicit-secret"


def test_bedrock_rejects_invalid_modes_and_clients():
    sdk = pytest.importorskip("botocore.client")
    from instructor.core.exceptions import ClientError, ModeError
    from instructor.v2.providers.bedrock.client import from_bedrock

    with pytest.raises(ClientError, match="BaseClient"):
        from_bedrock("not a client")  # ty: ignore[no-matching-overload]
    with pytest.raises(ModeError):
        from_bedrock(sdk.BaseClient.__new__(sdk.BaseClient), mode=Mode.PARALLEL_TOOLS)
