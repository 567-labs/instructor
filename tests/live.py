"""Gate live calls before fixture setup and require evidence from each configured CI job."""

import os

import pytest

from instructor._optional import _available
from tests.llm.shared_config import CREDENTIALS, DECISIONS, DOCUMENTED, MODEL_ENV, SMOKE_ONLY, SPECS


def missing(prefix: str, contract: str, *, paid: bool) -> str | None:
    if contract == "decisions" and not paid:
        return "Live Decisions calls require --run-decisions-live"
    alternatives = CREDENTIALS.get(prefix, ((f"{prefix.upper()}_API_KEY",),))
    if not any(all(map(os.getenv, keys)) for keys in alternatives):
        required = " or ".join(" + ".join(keys) for keys in alternatives)
        return f"{required} is not configured"
    model = MODEL_ENV.get(prefix)
    if model and contract not in ("documented", "decisions") and not os.getenv(model):
        return f"{model} is not configured"
    return None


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
    local = not (os.getenv("CI") or os.getenv("INSTRUCTOR_ENV") == "CI")
    sdks = ("httpx", "httpx2") if decisions else (SPECS[prefix].sdk_module,)
    if not reason and local and not any(map(_available, sdks)):
        reason = f"{sdks[0]} package is not installed"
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
            model = MODEL_ENV.get(provider)
            smoke = provider in SMOKE_ONLY or (model and not (os.getenv(model) or os.getenv(f"HAS_{model}") == "true"))
            self.required = {"documented"} if smoke else self.required | {"documented"}
        self.skips: set[str] = set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        pending = self.required.copy()
        for item in session.items:
            if item.get_closest_marker("skip"):
                continue
            tags = dict(item.user_properties)
            suite = tags.get("provider"), tags.get("decisions")
            if suite != self.suite or (self.required == {"documented"} and tags["contract"] != "documented"):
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
        if (tags.get("provider"), tags.get("decisions")) != self.suite:
            return
        if report.skipped:
            self.skips.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.required.discard(tags["contract"])

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus or session.config.option.collectonly or hasattr(session.config, "workerinput"):
            return
        if self.skips:
            pytest.exit(f"Configured live cases skipped at runtime: {sorted(self.skips)}", pytest.ExitCode.USAGE_ERROR)
        if self.required:
            pytest.exit(f"No passing cases for {sorted(self.required)}", pytest.ExitCode.USAGE_ERROR)
