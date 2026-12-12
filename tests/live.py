"""Gate live calls before fixture setup and require evidence from each configured CI job."""

import os

import pytest

from instructor._optional import _available
from tests.llm.shared_config import DECISIONS, DOCUMENTED, MODEL_ENV, SMOKE_ONLY, SPECS


def missing(prefix: str, contract: str, *, paid: bool) -> str | None:
    if contract == "decisions" and not paid:
        return "Live Decisions calls require --run-decisions-live"
    keys = [f"{prefix.upper()}_API_KEY"]
    if prefix == "cohere" and os.getenv("CO_API_KEY"):
        keys = ["CO_API_KEY"]
    elif prefix == "vertexai":
        keys = ["GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"]
    elif prefix == "bedrock":
        keys = ["AWS_PROFILE"] if os.getenv("AWS_PROFILE") else ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]
    elif prefix == "azure_openai":
        keys = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_AD_TOKEN" if os.getenv("AZURE_OPENAI_AD_TOKEN") else keys[0]]
    if contract not in ("documented", "decisions") and prefix in MODEL_ENV:
        keys.append(MODEL_ENV[prefix])
    return next((f"{name} is not configured" for name in keys if not os.getenv(name)), None)


def mark_live(item: pytest.Item) -> None:
    params = getattr(getattr(item, "callspec", None), "params", {})
    tags = {k: v for mark in item.iter_markers("llm") for k, v in mark.kwargs.items()}
    prefix = params.get("provider", tags.get("provider"))
    contract = "decisions" if item.path.parent.name == "test_decisions" else tags.get("contract", "")
    decisions = contract == "decisions"
    if prefix not in (DECISIONS if decisions else SPECS):
        raise pytest.UsageError(f"Unknown or missing live provider for {item.nodeid}")
    item.add_marker(pytest.mark.llm(provider=prefix))
    reason = missing(prefix, contract, paid=item.config.getoption("run_decisions_live", False))
    if not reason and not (os.getenv("CI") or os.getenv("INSTRUCTOR_ENV") == "CI"):
        sdk = "httpx" if decisions else SPECS[prefix].sdk_module
        if not _available(sdk) and not (decisions and _available("httpx2")):
            reason = f"{sdk} package is not installed"
    if reason:
        item.add_marker(pytest.mark.skip(reason=reason))
        return
    if contract in ("factory", "decisions"):
        if not isinstance(params.get("asynchronous"), bool):
            raise pytest.UsageError(f"Missing sync or async parameter on {item.nodeid}")
        contract = "async" if params["asynchronous"] else "sync"
    item.user_properties.extend([("provider", prefix), ("contract", contract), ("decisions", decisions)])


class LiveChecks:
    def __init__(self, provider: str, *, decisions: bool):
        self.suite = (provider, decisions)
        self.required = {"sync", "async"}
        if not decisions and provider in DOCUMENTED:
            self.required.add("documented")
            model = MODEL_ENV.get(provider)
            if provider in SMOKE_ONLY or (model and not (os.getenv(model) or os.getenv(f"HAS_{model}") == "true")):
                self.required = {"documented"}
        self.skips: set[str] = set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        pending = self.required.copy()
        for item in session.items:
            if item.get_closest_marker("skip"):
                continue
            tags = dict(item.user_properties)
            if (tags.get("provider"), tags.get("decisions")) != self.suite or (
                self.required == {"documented"} and tags["contract"] != "documented"
            ):
                reason = f"Unselected live case: {item.nodeid}"
                break
            pending.discard(tags["contract"])
        else:
            if not pending:
                return
            reason = f"No runnable cases for {self.suite[0]}: {sorted(pending)}"
        if not hasattr(session.config, "workerinput"):
            raise pytest.UsageError(reason)
        session.items.clear()
        session.shouldstop = reason

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        tags = dict(report.user_properties)
        if (tags.get("provider"), tags.get("decisions")) == self.suite:
            if report.when == "call" and report.passed:
                self.required.discard(tags["contract"])
            if report.skipped:
                self.skips.add(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus or session.config.option.collectonly or hasattr(session.config, "workerinput"):
            return
        if self.skips:
            pytest.exit(f"Configured live cases skipped at runtime: {sorted(self.skips)}", pytest.ExitCode.USAGE_ERROR)
        if self.required:
            pytest.exit(f"No passing cases for {sorted(self.required)}", pytest.ExitCode.USAGE_ERROR)
