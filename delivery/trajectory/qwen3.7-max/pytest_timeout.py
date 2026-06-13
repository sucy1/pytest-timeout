"""Timeout for tests to stop hanging testruns.

This plugin will dump the stack and terminate the test.  This can be
useful when running tests on a continuous integration server.

If the platform supports SIGALRM this is used to raise an exception in
the test, otherwise os._exit(1) is used.
"""

from __future__ import annotations

import inspect
import logging
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    pass

__all__ = ("Settings", "is_debugging")

logger = logging.getLogger(__name__)

SESSION_TIMEOUT_KEY = pytest.StashKey[float]()
SESSION_EXPIRE_KEY = pytest.StashKey[float]()
PYTEST_FAILURE_MESSAGE = "Timeout (>%ss) from pytest-timeout."

HAVE_SIGALRM = hasattr(signal, "SIGALRM")
DEFAULT_METHOD = "signal" if HAVE_SIGALRM else "thread"
VALID_METHODS = ("signal", "thread")

TIMEOUT_DESC = """
Timeout in seconds before dumping the stacks.  Default is 0 which
means no timeout.
""".strip()
METHOD_DESC = """
Timeout mechanism to use.  'signal' uses SIGALRM, 'thread' uses a timer
thread.  If unspecified 'signal' is used on platforms which support
SIGALRM, otherwise 'thread' is used.
""".strip()
FUNC_ONLY_DESC = """
When set to True, defers the timeout evaluation to only the test
function body, ignoring the time it takes when evaluating any fixtures
used in the test.
""".strip()
DISABLE_DEBUGGER_DETECTION_DESC = """
When specified, disables debugger detection. breakpoint(), pdb.set_trace(), etc.
will be interrupted by the timeout.
""".strip()
SESSION_TIMEOUT_DESC = """
Timeout in seconds for entire session.  Default is None which
means no timeout. Timeout is checked between tests, and will not interrupt a test
in progress.
""".strip()

# bdb covers pdb, ipdb, and possibly others
# pydevd covers PyCharm, VSCode, and possibly others
KNOWN_DEBUGGING_MODULES = frozenset({"pydevd", "bdb", "pydevd_frame_evaluator"})


@dataclass(frozen=True)
class Settings:
    """Immutable timeout configuration settings."""

    timeout: float | None = None
    method: str | None = None
    func_only: bool | None = None
    disable_debugger_detection: bool | None = None


class _SuppressTimeoutState:
    """Thread-safe state manager for suppressing timeouts during debugging.

    Replaces the module-level SUPPRESS_TIMEOUT global with a controllable,
    resettable mechanism that supports context-manager usage.
    """

    def __init__(self) -> None:
        self._suppressed = False
        self._lock = threading.Lock()

    @property
    def suppressed(self) -> bool:
        with self._lock:
            return self._suppressed

    def suppress(self) -> None:
        with self._lock:
            self._suppressed = True

    def reset(self) -> None:
        with self._lock:
            self._suppressed = False

    def __bool__(self) -> bool:
        return self.suppressed

    def __enter__(self) -> _SuppressTimeoutState:
        self.suppress()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.reset()


_suppress_timeout = _SuppressTimeoutState()


# ---------------------------------------------------------------------------
# Pytest hooks
# ---------------------------------------------------------------------------


@pytest.hookimpl
def pytest_addoption(parser: pytest.Parser) -> None:
    """Add options to control the timeout plugin."""
    group = parser.getgroup(
        "timeout",
        "Interrupt test run and dump stacks of all threads after a test times out",
    )
    group.addoption("--timeout", type=float, help=TIMEOUT_DESC)
    group.addoption(
        "--timeout_method",
        action="store",
        choices=list(VALID_METHODS),
        help="Deprecated, use --timeout-method",
    )
    group.addoption(
        "--timeout-method",
        dest="timeout_method",
        action="store",
        choices=list(VALID_METHODS),
        help=METHOD_DESC,
    )
    group.addoption(
        "--timeout-disable-debugger-detection",
        dest="timeout_disable_debugger_detection",
        action="store_true",
        help=DISABLE_DEBUGGER_DETECTION_DESC,
    )
    group.addoption(
        "--session-timeout",
        action="store",
        dest="session_timeout",
        default=None,
        type=float,
        metavar="SECONDS",
        help=SESSION_TIMEOUT_DESC,
    )
    parser.addini("timeout", TIMEOUT_DESC)
    parser.addini("timeout_method", METHOD_DESC)
    parser.addini("timeout_func_only", FUNC_ONLY_DESC, type="bool", default=False)
    parser.addini(
        "timeout_disable_debugger_detection",
        DISABLE_DEBUGGER_DETECTION_DESC,
        type="bool",
        default=False,
    )
    parser.addini("session_timeout", SESSION_TIMEOUT_DESC)


class TimeoutHooks:
    """Timeout specific hooks."""

    @pytest.hookspec(firstresult=True)
    def pytest_timeout_set_timer(
        self, item: pytest.Item, settings: Settings
    ) -> bool | None:
        """Called at timeout setup.

        'item' is a pytest node to setup timeout for.

        Can be overridden by plugins for alternative timeout implementation strategies.
        """

    @pytest.hookspec(firstresult=True)
    def pytest_timeout_cancel_timer(self, item: pytest.Item) -> bool | None:
        """Called at timeout teardown.

        'item' is a pytest node which was used for timeout setup.

        Can be overridden by plugins for alternative timeout implementation strategies.
        """


def pytest_addhooks(pluginmanager: pytest.PytestPluginManager) -> None:
    """Register timeout-specific hooks."""
    pluginmanager.add_hookspecs(TimeoutHooks)


@pytest.hookimpl
def pytest_configure(config: pytest.Config) -> None:
    """Register the marker so it shows up in --markers output."""
    config.addinivalue_line(
        "markers",
        "timeout(timeout, method=None, func_only=False, "
        "disable_debugger_detection=False): Set a timeout, timeout "
        "method and func_only evaluation on just one test item.  The first "
        "argument, *timeout*, is the timeout in seconds while the keyword, "
        "*method*, takes the same values as the --timeout-method option. The "
        "*func_only* keyword, when set to True, defers the timeout evaluation "
        "to only the test function body, ignoring the time it takes when "
        "evaluating any fixtures used in the test. The "
        "*disable_debugger_detection* keyword, when set to True, disables "
        "debugger detection, allowing breakpoint(), pdb.set_trace(), etc. "
        "to be interrupted",
    )

    settings = get_env_settings(config)
    config._env_timeout = settings.timeout  # type: ignore[attr-defined]
    config._env_timeout_method = settings.method  # type: ignore[attr-defined]
    config._env_timeout_func_only = settings.func_only  # type: ignore[attr-defined]
    config._env_timeout_disable_debugger_detection = (  # type: ignore[attr-defined]
        settings.disable_debugger_detection
    )

    timeout = config.getoption("session_timeout")
    if timeout is None:
        ini = config.getini("session_timeout")
        if ini:
            timeout = _validate_field("timeout", ini, "config file")
    if timeout is not None:
        expire_time = time.time() + timeout
    else:
        expire_time = 0.0
        timeout = 0.0
    config.stash[SESSION_TIMEOUT_KEY] = timeout
    config.stash[SESSION_EXPIRE_KEY] = expire_time


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: pytest.Item | None
) -> object | None:
    """Hook in timeouts to the runtest protocol.

    If the timeout is set on the entire test, including setup and
    teardown, then this hook installs the timeout. Otherwise
    pytest_runtest_call is used.
    """
    hooks = item.config.pluginmanager.hook
    settings = _get_item_settings(item)
    is_timeout = settings.timeout is not None and settings.timeout > 0
    if is_timeout and settings.func_only is False:
        hooks.pytest_timeout_set_timer(item=item, settings=settings)
    yield
    if is_timeout and settings.func_only is False:
        hooks.pytest_timeout_cancel_timer(item=item)

    # Check session timeout
    expire_time = item.session.config.stash[SESSION_EXPIRE_KEY]
    if expire_time and (expire_time < time.time()):
        timeout = item.session.config.stash[SESSION_TIMEOUT_KEY]
        item.session.shouldfail = f"session-timeout: {timeout} sec exceeded"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> object | None:
    """Hook in timeouts to the test function call only.

    If the timeout is set on only the test function this hook installs
    the timeout, otherwise pytest_runtest_protocol is used.
    """
    hooks = item.config.pluginmanager.hook
    settings = _get_item_settings(item)
    is_timeout = settings.timeout is not None and settings.timeout > 0
    if is_timeout and settings.func_only is True:
        hooks.pytest_timeout_set_timer(item=item, settings=settings)
    yield
    if is_timeout and settings.func_only is True:
        hooks.pytest_timeout_cancel_timer(item=item)
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_report_header(config: pytest.Config) -> list[str] | None:
    """Add timeout config to pytest header."""
    timeout_header: list[str] = []

    if config._env_timeout:  # type: ignore[attr-defined]
        timeout_header.append(
            f"timeout: {config._env_timeout}s\n"  # type: ignore[attr-defined]
            f"timeout method: {config._env_timeout_method}\n"  # type: ignore[attr-defined]
            f"timeout func_only: {config._env_timeout_func_only}"  # type: ignore[attr-defined]
        )

    session_timeout = config.getoption("session_timeout")
    if session_timeout:
        timeout_header.append(f"session timeout: {session_timeout}s")
    return timeout_header or None


@pytest.hookimpl(tryfirst=True)
def pytest_exception_interact(
    node: pytest.Item | pytest.Collector,
    call: pytest.CallInfo[object],
    report: pytest.TestReport | pytest.CollectReport,
) -> None:
    """Stop the timeout when pytest enters pdb in post-mortem mode."""
    hooks = node.config.pluginmanager.hook
    hooks.pytest_timeout_cancel_timer(item=node)


@pytest.hookimpl
def pytest_enter_pdb(config: pytest.Config, pdb: Any) -> None:
    """Stop the timeouts when we entered pdb.

    This stops timeouts from triggering when pytest's builtin pdb
    support notices we entered pdb.  Uses the _SuppressTimeoutState
    manager for fine-grained control.
    """
    _suppress_timeout.suppress()


# ---------------------------------------------------------------------------
# Debugger detection
# ---------------------------------------------------------------------------


def is_debugging(trace_func: Callable[..., Any] | None = None) -> bool:
    """Detect if a debugging session is in progress.

    This looks at both pytest's builtin pdb support as well as
    externally installed debuggers using some heuristics.

    This is done by checking if either of the following conditions is
    true:

    1. Examines the trace function to see if the module it originates
       from is in KNOWN_DEBUGGING_MODULES.
    2. Check if _suppress_timeout is set to True.

    :param trace_func: the current trace function, if not given will use
        sys.gettrace(). Used to unit-test this function.
    """
    if _suppress_timeout:
        return True
    if trace_func is None:
        trace_func = sys.gettrace()
    trace_module = None
    if trace_func:
        trace_module = inspect.getmodule(trace_func) or inspect.getmodule(
            trace_func.__class__
        )
    if trace_module:
        parts = trace_module.__name__.split(".")
        if any(
            part.startswith(name) for name in KNOWN_DEBUGGING_MODULES for part in parts
        ):
            return True

    # For 3.12+, sys.monitoring is used for tracing.
    # Check if any debugger has been registered.
    if hasattr(sys, "monitoring"):
        return sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None
    return False


# ---------------------------------------------------------------------------
# Timeout hook implementations
# ---------------------------------------------------------------------------


@pytest.hookimpl(trylast=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> bool:
    """Set up a timeout trigger and handler."""
    timeout_method = _resolve_method(item, settings.method)

    if timeout_method == "signal":
        _setup_signal_timeout(item, settings)
    elif timeout_method == "thread":
        _setup_thread_timeout(item, settings)
    return True


@pytest.hookimpl(trylast=True)
def pytest_timeout_cancel_timer(item: pytest.Item) -> bool:
    """Cancel the timeout trigger if it was set."""
    cancel = getattr(item, "cancel_timeout", None)
    if cancel:
        cancel()
    return True


# ---------------------------------------------------------------------------
# Settings resolution
# ---------------------------------------------------------------------------


def get_env_settings(config: pytest.Config) -> Settings:
    """Return the configured timeout settings from environment and config file."""
    timeout: float | None = config.getvalue("timeout")
    if timeout is None:
        timeout = _validate_field(
            "timeout",
            os.environ.get("PYTEST_TIMEOUT"),
            "PYTEST_TIMEOUT environment variable",
        )
    if timeout is None:
        ini = config.getini("timeout")
        if ini:
            timeout = _validate_field("timeout", ini, "config file")

    method: str | None = config.getvalue("timeout_method")
    if method is None:
        ini = config.getini("timeout_method")
        if ini:
            method = _validate_field("method", ini, "config file")
    if method is None:
        method = DEFAULT_METHOD

    func_only: bool | None = config.getini("timeout_func_only")

    disable_debugger_detection: bool | None = config.getvalue(
        "timeout_disable_debugger_detection"
    )
    if disable_debugger_detection is None:
        ini = config.getini("timeout_disable_debugger_detection")
        if ini:
            disable_debugger_detection = _validate_field(
                "disable_debugger_detection", ini, "config file"
            )

    return Settings(timeout, method, func_only, disable_debugger_detection)


def _get_item_settings(
    item: pytest.Item, marker: pytest.Mark | None = None
) -> Settings:
    """Return resolved settings for a test item, merging marker + env config."""
    if marker is None:
        marker = item.get_closest_marker("timeout")

    if marker is not None:
        marker_settings = _parse_marker(marker)
        timeout = _validate_field("timeout", marker_settings.timeout, "marker")
        method = _validate_field("method", marker_settings.method, "marker")
        func_only = _validate_field("func_only", marker_settings.func_only, "marker")
        disable_debugger_detection = _validate_field(
            "disable_debugger_detection",
            marker_settings.disable_debugger_detection,
            "marker",
        )
    else:
        timeout = method = func_only = disable_debugger_detection = None

    return Settings(
        timeout=(
            timeout if timeout is not None else item.config._env_timeout  # type: ignore[attr-defined]
        ),
        method=(
            method if method is not None else item.config._env_timeout_method  # type: ignore[attr-defined]
        ),
        func_only=(
            func_only if func_only is not None else item.config._env_timeout_func_only  # type: ignore[attr-defined]
        ),
        disable_debugger_detection=(
            disable_debugger_detection
            if disable_debugger_detection is not None
            else item.config._env_timeout_disable_debugger_detection  # type: ignore[attr-defined]
        ),
    )


# ---------------------------------------------------------------------------
# Marker parsing
# ---------------------------------------------------------------------------


_MARKER_KWARG_FIELDS = frozenset(f.name for f in fields(Settings))


def _parse_marker(marker: pytest.Mark) -> Settings:
    """Parse a timeout marker into a Settings object.

    The marker accepts:
      - Positional: ``@pytest.mark.timeout(timeout, method)``
      - Keyword: ``@pytest.mark.timeout(timeout=X, method=Y, ...)``

    Values are not validated here — that is done by ``_validate_field``.
    """
    if not marker.args and not marker.kwargs:
        raise TypeError("Timeout marker must have at least one argument")

    values: dict[str, Any] = {}

    # Process keyword arguments
    for kw, val in marker.kwargs.items():
        if kw not in _MARKER_KWARG_FIELDS:
            raise TypeError(f"Invalid keyword argument for timeout marker: {kw}")
        values[kw] = val

    # Process positional arguments
    positional_keys = ("timeout", "method")
    for i, arg in enumerate(marker.args):
        if i >= len(positional_keys):
            raise TypeError("Too many arguments for timeout marker")
        key = positional_keys[i]
        if key in values:
            raise TypeError(f"Multiple values for {key} argument of timeout marker")
        values[key] = arg

    return Settings(**values)


# ---------------------------------------------------------------------------
# Unified validation
# ---------------------------------------------------------------------------


def _validate_field(name: str, value: Any, source: str) -> Any:
    """Validate a single Settings field by name.

    :param name: field name — one of 'timeout', 'method', 'func_only',
                 'disable_debugger_detection'.
    :param value: raw value (may be None, string from env/ini, or typed).
    :param source: human-readable origin for error messages.
    :returns: the validated/coerced value, or None.
    """
    if value is None:
        return None

    if name == "timeout":
        try:
            return float(value)
        except (ValueError, TypeError) as err:
            raise ValueError(f"Invalid timeout {value!r} from {source}") from err

    if name == "method":
        if value not in VALID_METHODS:
            raise ValueError(
                f"Invalid method {value!r} from {source}; "
                f"must be one of {', '.join(VALID_METHODS)}"
            )
        return value

    if name in ("func_only", "disable_debugger_detection"):
        if not isinstance(value, bool):
            raise ValueError(f"Invalid {name} value {value!r} from {source}")
        return value

    raise ValueError(f"Unknown setting {name!r}")


# ---------------------------------------------------------------------------
# Timeout mechanisms
# ---------------------------------------------------------------------------


def _resolve_method(item: pytest.Item, method: str | None) -> str:
    """Resolve the timeout method, falling back to thread if signal is unusable."""
    resolved = method or DEFAULT_METHOD
    if (
        resolved == "signal"
        and threading.current_thread() is not threading.main_thread()
    ):
        logger.debug(
            "timeout: signal method requested but not on main thread, using thread"
        )
        return "thread"
    return resolved


def _setup_signal_timeout(item: pytest.Item, settings: Settings) -> None:
    """Install SIGALRM-based timeout."""

    def handler(signum: int, frame: Any) -> None:
        __tracebackhide__ = True
        timeout_sigalrm(item, settings)

    def cancel() -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)

    item.cancel_timeout = cancel  # type: ignore[attr-defined]
    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, settings.timeout)  # type: ignore[arg-type]


def _setup_thread_timeout(item: pytest.Item, settings: Settings) -> None:
    """Install threading.Timer-based timeout."""
    timer = threading.Timer(settings.timeout, timeout_timer, (item, settings))  # type: ignore[arg-type]
    timer.name = f"{__name__} {item.nodeid}"

    def cancel() -> None:
        timer.cancel()
        timer.join()

    item.cancel_timeout = cancel  # type: ignore[attr-defined]
    timer.start()


def timeout_sigalrm(item: pytest.Item, settings: Settings) -> None:
    """Dump stack of threads and raise an exception.

    This will output the stacks of any threads other than the
    current to stderr and then raise a pytest.fail, thus
    terminating the test.
    """
    if not settings.disable_debugger_detection and is_debugging():
        logger.debug("timeout: debugger detected, suppressing SIGALRM timeout")
        return
    __tracebackhide__ = True
    nthreads = len(threading.enumerate())
    terminal = item.config.get_terminal_writer()
    if nthreads > 1:
        terminal.sep("+", title="Timeout")
    dump_stacks(terminal)
    if nthreads > 1:
        terminal.sep("+", title="Timeout")
    pytest.fail(PYTEST_FAILURE_MESSAGE % settings.timeout)


def timeout_timer(item: pytest.Item, settings: Settings) -> None:
    """Dump stack of threads and call os._exit().

    This disables the capturemanager and dumps stdout and stderr.
    Then the stacks are dumped and os._exit(1) is called.
    """
    if not settings.disable_debugger_detection and is_debugging():
        logger.debug("timeout: debugger detected, suppressing timer timeout")
        return
    terminal = item.config.get_terminal_writer()
    try:
        _dump_captured_output(item, terminal)
        terminal.sep("+", title="Timeout")
        dump_stacks(terminal)
        terminal.sep("+", title="Timeout")
    except Exception:
        logger.exception("timeout: error while dumping stacks")
        traceback.print_exc()
    finally:
        terminal.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def _dump_captured_output(item: pytest.Item, terminal: Any) -> None:
    """Dump captured stdout, stderr, and log output to the terminal."""
    capman = item.config.pluginmanager.getplugin("capturemanager")
    if capman:
        capman.suspend_global_capture(item)
        stdout, stderr = capman.read_global_capture()
    else:
        stdout, stderr = None, None

    caplog = item.config.pluginmanager.getplugin("_capturelog")
    if caplog and hasattr(item, "capturelog_handler"):
        log = item.capturelog_handler.stream.getvalue()  # type: ignore[attr-defined]
        if log:
            terminal.sep("~", title="Captured log")
            terminal.write(log)
    if stdout:
        terminal.sep("~", title="Captured stdout")
        terminal.write(stdout)
    if stderr:
        terminal.sep("~", title="Captured stderr")
        terminal.write(stderr)


# ---------------------------------------------------------------------------
# Stack dumping
# ---------------------------------------------------------------------------


def dump_stacks(terminal: Any) -> None:
    """Dump the stacks of all threads except the current thread."""
    current_ident = threading.current_thread().ident
    for thread_ident, frame in sys._current_frames().items():
        if thread_ident == current_ident:
            continue
        thread_name = _get_thread_name(thread_ident)
        terminal.sep("~", title=f"Stack of {thread_name} ({thread_ident})")
        terminal.write("".join(traceback.format_stack(frame)))


def _get_thread_name(thread_ident: int) -> str:
    """Look up a thread's name by its ident."""
    for t in threading.enumerate():
        if t.ident == thread_ident:
            return t.name
    return "<unknown>"
