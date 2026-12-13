"""Gate live calls before fixture setup and require evidence from each configured CI job."""

import os

import pytest

from instructor._optional import _available
from tests.llm.shared_config import CREDENTIALS, DECISIONS, DOCUMENTED, MODEL_ENV, SMOKE_ONLY, SPECS

CALLS = {False: "sync", True: "async"}
SDKS = {(p, False): (s.sdk_module,) for p, s in SPECS.items()} | {(p, True): ("httpx", "httpx2") for p in DECISIONS}


def missing_model_env(prefix: str, contract: str = "factory") -> str | None:
    env = MODEL_ENV.get(prefix)
    return env if env and contract not in ("documented", "decisions") and not os.getenv(env) else None


def missing(prefix: str, contract: str, *, paid: bool, sdks: tuple[str | None, ...] = ()) -> str | None:
    if contract == "decisions" and not paid:
        return "Live Decisions calls require --run-decisions-live"
    alternatives = CREDENTIALS.get(prefix, ((f"{prefix.upper()}_API_KEY",),))
    if not any(all(map(os.getenv, keys)) for keys in alternatives):
        required = " or ".join(" + ".join(keys) for keys in alternatives)
        return f"{required} is not configured"
    if model := missing_model_env(prefix, contract):
        return f"{model} is not configured"
    # Only local runs can skip missing SDKs. In CI a missing install must fail.
    if not sdks or os.getenv("CI") or os.getenv("INSTRUCTOR_ENV") == "CI" or any(map(_available, sdks)):
        return None
    return f"{sdks[0]} package is not installed"


def mark_live(item: pytest.Item) -> None:
    params = getattr(getattr(item, "callspec", None), "params", {})
    tags = {k: v for mark in item.iter_markers("llm") for k, v in mark.kwargs.items()}
    prefix = params.get("provider", tags.get("provider"))
    contract = "decisions" if item.path.parent.name == "test_decisions" else tags.get("contract", "")
    decisions = contract == "decisions"
    if (sdks := SDKS.get((prefix, decisions))) is None:
        raise pytest.UsageError(f"Unknown or missing live provider for {item.nodeid}")
    item.add_marker(pytest.mark.llm(provider=prefix))
    if reason := missing(prefix, contract, paid=item.config.getoption("run_decisions_live", False), sdks=sdks):
        item.add_marker(pytest.mark.skip(reason=reason))
        return
    if contract in ("factory", "decisions"):
        if not isinstance(params.get("asynchronous"), bool):
            raise pytest.UsageError(f"Missing sync or async parameter on {item.nodeid}")
        contract = CALLS[params["asynchronous"]]
    item.user_properties.extend([("provider", prefix), ("contract", contract), ("decisions", decisions)])


class LiveChecks:
    def __init__(self, provider: str, *, decisions: bool):
        self.suite = dict(provider=provider, decisions=decisions)
        self.skips: set[str] = set()
        self.required = set(CALLS.values())
        if decisions or provider not in DOCUMENTED:
            return
        self.required.add("documented")
        # A model promised by the plan must be present in the test step.
        model = missing_model_env(provider)
        if provider in SMOKE_ONLY or (model and os.getenv(f"HAS_{model}") != "true"):
            self.suite["contract"] = "documented"
            self.required = {"documented"}

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        runnable = [(i.nodeid, dict(i.user_properties)) for i in session.items if not i.get_closest_marker("skip")]
        unexpected = [name for name, tags in runnable if not self.suite.items() <= tags.items()]
        if unexpected:
            reason = f"Unselected live case: {unexpected[0]}"
        elif pending := self.required - {tags.get("contract") for _, tags in runnable}:
            reason = f"No runnable cases for {self.suite['provider']}: {sorted(pending)}"
        else:
            return
        if not hasattr(session.config, "workerinput"):
            raise pytest.UsageError(reason)
        session.items.clear()
        session.shouldstop = reason

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        tags = dict(report.user_properties)
        if not self.suite.items() <= tags.items():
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
