"""Timeout for tests to stop hanging testruns.

This plugin will dump the stack and terminate the test.  This can be
useful when running tests on a continuous integration server.

If the platform supports SIGALRM this is used to raise an exception in
the test, otherwise os._exit(1) is used.
"""

from __future__ import annotations

import inspect
import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = ("Settings", "is_debugging")
SESSION_TIMEOUT_KEY = pytest.StashKey[float]()
SESSION_EXPIRE_KEY = pytest.StashKey[float]()
PYTEST_FAILURE_MESSAGE = "Timeout (>%ss) from pytest-timeout."

HAVE_SIGALRM = hasattr(signal, "SIGALRM")
DEFAULT_METHOD = "signal" if HAVE_SIGALRM else "thread"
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
KNOWN_DEBUGGING_MODULES = {"pydevd", "bdb", "pydevd_frame_evaluator"}
_SETTINGS_FIELDS = ("timeout", "method", "func_only", "disable_debugger_detection")


@dataclass(frozen=True, slots=True)
class Settings:
    """Timeout settings for a test item."""

    timeout: float | None = None
    method: str | None = None
    func_only: bool | None = None
    disable_debugger_detection: bool | None = None

    def __getitem__(self, index: int) -> object:
        """Backward-compatible index access."""
        return getattr(self, _SETTINGS_FIELDS[index])

    def __iter__(self):
        """Backward-compatible iteration."""
        return iter(getattr(self, f) for f in _SETTINGS_FIELDS)

    def __len__(self) -> int:
        return len(_SETTINGS_FIELDS)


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
        choices=["signal", "thread"],
        help="Deprecated, use --timeout-method",
    )
    group.addoption(
        "--timeout-method",
        dest="timeout_method",
        action="store",
        choices=["signal", "thread"],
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
    def pytest_timeout_set_timer(self, item, settings):
        """Called at timeout setup.

        'item' is a pytest node to setup timeout for.

        Can be overridden by plugins for alternative timeout implementation strategies.

        """

    @pytest.hookspec(firstresult=True)
    def pytest_timeout_cancel_timer(self, item):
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
    config._env_timeout = settings.timeout
    config._env_timeout_method = settings.method
    config._env_timeout_func_only = settings.func_only
    config._env_timeout_disable_debugger_detection = settings.disable_debugger_detection

    timeout = config.getoption("session_timeout")
    if timeout is None:
        ini = config.getini("session_timeout")
        if ini:
            timeout = _validate_field("timeout", ini, "config file")
    if timeout is not None:
        expire_time = time.time() + timeout
    else:
        expire_time = 0
        timeout = 0
    config.stash[SESSION_TIMEOUT_KEY] = timeout
    config.stash[SESSION_EXPIRE_KEY] = expire_time


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, None, None]:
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

    #  check session timeout
    expire_time = item.session.config.stash[SESSION_EXPIRE_KEY]
    if expire_time and (expire_time < time.time()):
        timeout = item.session.config.stash[SESSION_TIMEOUT_KEY]
        item.session.shouldfail = f"session-timeout: {timeout} sec exceeded"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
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


@pytest.hookimpl(tryfirst=True)
def pytest_report_header(config: pytest.Config) -> list[str] | None:
    """Add timeout config to pytest header."""
    timeout_header = []

    if config._env_timeout:
        timeout_header.append(
            f"timeout: {config._env_timeout}s\n"
            f"timeout method: {config._env_timeout_method}\n"
            f"timeout func_only: {config._env_timeout_func_only}"
        )

    session_timeout = config.getoption("session_timeout")
    if session_timeout:
        timeout_header.append(f"session timeout: {session_timeout}s")
    if timeout_header:
        return timeout_header
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_exception_interact(node: pytest.Item | pytest.Collector) -> None:
    """Stop the timeout when pytest enters pdb in post-mortem mode."""
    hooks = node.config.pluginmanager.hook
    hooks.pytest_timeout_cancel_timer(item=node)


@pytest.hookimpl
def pytest_enter_pdb() -> None:
    """Stop the timeouts when we entered pdb.

    This stops timeouts from triggering when pytest's builtin pdb
    support notices we entered pdb.
    """
    # Since pdb.set_trace happens outside any pytest control, we don't have
    # any pytest ``item`` here, so we cannot use timeout_teardown. Thus, we
    # need another way to signify that the timeout should not be performed.
    _debugger_state.suppress()


@pytest.hookimpl
def pytest_leave_pdb() -> None:
    """Reset timeout suppression when leaving pdb."""
    _debugger_state.reset()


class _DebuggerState:
    """Track debugger suppression state.

    Provides finer-grained control than a global boolean,
    allowing suppression to be scoped and reset when leaving pdb.
    """

    __slots__ = ("_suppressed",)

    def __init__(self) -> None:
        self._suppressed: bool = False

    @property
    def suppressed(self) -> bool:
        return self._suppressed

    def suppress(self) -> None:
        """Suppress timeout (called when entering pdb)."""
        self._suppressed = True

    def reset(self) -> None:
        """Reset suppression (called when leaving pdb)."""
        self._suppressed = False


_debugger_state = _DebuggerState()


def is_debugging(trace_func: object | None = None) -> bool:
    """Detect if a debugging session is in progress.

    This looks at both pytest's builtin pdb support as well as
    externally installed debuggers using some heuristics.

    This is done by checking if either of the following conditions is
    true:

    1. Examines the trace function to see if the module it originates
       from is in KNOWN_DEBUGGING_MODULES.
    2. Check if debugger state is suppressed (set via pytest_enter_pdb).

    :param trace_func: the current trace function, if not given will use
        sys.gettrace(). Used to unit-test this function.
    """
    if _debugger_state.suppressed:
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
        for name in KNOWN_DEBUGGING_MODULES:
            if any(part.startswith(name) for part in parts):
                return True

    # For 3.12, sys.monitoring is used for tracing.
    # Check if any debugger has been registered.
    if hasattr(sys, "monitoring"):
        return sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None
    return False


@pytest.hookimpl(trylast=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Settings) -> bool:
    """Setup up a timeout trigger and handler."""
    timeout_method = settings.method
    if (
        timeout_method == "signal"
        and threading.current_thread() is not threading.main_thread()
    ):
        timeout_method = "thread"

    if timeout_method == "signal":

        def handler(signum, frame):
            __tracebackhide__ = True
            timeout_sigalrm(item, settings)

        def cancel():
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)

        item.cancel_timeout = cancel
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, settings.timeout)
    elif timeout_method == "thread":
        timer = threading.Timer(settings.timeout, timeout_timer, (item, settings))
        timer.name = f"{__name__} {item.nodeid}"

        def cancel():
            timer.cancel()
            timer.join()

        item.cancel_timeout = cancel
        timer.start()
    return True


@pytest.hookimpl(trylast=True)
def pytest_timeout_cancel_timer(item: pytest.Item) -> bool:
    """Cancel the timeout trigger if it was set."""
    # When skipping is raised from a pytest_runtest_setup function
    # (as is the case when using the pytest.mark.skipif marker) we
    # may be called without our setup counterpart having been
    # called.
    cancel = getattr(item, "cancel_timeout", None)
    if cancel:
        cancel()
    return True


def get_env_settings(config: pytest.Config) -> Settings:
    """Return the configured timeout settings.

    This looks up the settings in the environment and config file.
    """
    timeout = config.getvalue("timeout")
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

    method = config.getvalue("timeout_method")
    if method is None:
        ini = config.getini("timeout_method")
        if ini:
            method = _validate_field("method", ini, "config file")
    if method is None:
        method = DEFAULT_METHOD

    func_only = config.getini("timeout_func_only")

    disable_debugger_detection = config.getvalue("timeout_disable_debugger_detection")
    if disable_debugger_detection is None:
        ini = config.getini("timeout_disable_debugger_detection")
        if ini:
            disable_debugger_detection = _validate_field(
                "disable_debugger_detection", ini, "config file"
            )

    return Settings(
        timeout=timeout,
        method=method,
        func_only=func_only,
        disable_debugger_detection=disable_debugger_detection,
    )


def _get_item_settings(
    item: pytest.Item,
    marker: pytest.Mark | None = None,
) -> Settings:
    """Return validated Settings for a test item."""
    timeout = method = func_only = disable_debugger_detection = None
    if not marker:
        marker = item.get_closest_marker("timeout")
    if marker is not None:
        parsed = _parse_marker(item.get_closest_marker(name="timeout"))
        timeout = _validate_field("timeout", parsed.timeout, "marker")
        method = _validate_field("method", parsed.method, "marker")
        func_only = _validate_field("func_only", parsed.func_only, "marker")
        disable_debugger_detection = _validate_field(
            "disable_debugger_detection",
            parsed.disable_debugger_detection,
            "marker",
        )
    if timeout is None:
        timeout = item.config._env_timeout
    if method is None:
        method = item.config._env_timeout_method
    if func_only is None:
        func_only = item.config._env_timeout_func_only
    if disable_debugger_detection is None:
        disable_debugger_detection = item.config._env_timeout_disable_debugger_detection
    return Settings(
        timeout=timeout,
        method=method,
        func_only=func_only,
        disable_debugger_detection=disable_debugger_detection,
    )


# Valid marker keyword arguments
_MARKER_KWARGS: frozenset[str] = frozenset(
    {"timeout", "method", "func_only", "disable_debugger_detection"}
)

# Mapping of positional argument index to field name
_MARKER_POSITIONAL: tuple[str, ...] = ("timeout", "method")


def _parse_marker(marker: pytest.Mark) -> Settings:
    """Parse a timeout marker into a Settings instance.

    Handles both positional and keyword arguments. Raises TypeError
    for invalid arguments or conflicts between positional and keyword.
    """
    if not marker.args and not marker.kwargs:
        raise TypeError("Timeout marker must have at least one argument")

    # Collect keyword arguments
    fields: dict[str, object] = {}
    for kw, val in marker.kwargs.items():
        if kw not in _MARKER_KWARGS:
            raise TypeError(f"Invalid keyword argument for timeout marker: {kw}")
        fields[kw] = val

    # Process positional arguments
    if len(marker.args) > len(_MARKER_POSITIONAL):
        raise TypeError("Too many arguments for timeout marker")

    for i, val in enumerate(marker.args):
        field_name = _MARKER_POSITIONAL[i]
        if field_name in fields:
            raise TypeError(
                f"Multiple values for {field_name} argument of timeout marker"
            )
        fields[field_name] = val

    return Settings(
        timeout=fields.get("timeout"),
        method=fields.get("method"),
        func_only=fields.get("func_only"),
        disable_debugger_detection=fields.get("disable_debugger_detection"),
    )


def _validate_field(
    field: str,
    value: object,
    where: str,
) -> float | str | bool | None:
    """Validate a single Settings field value.

    Returns None if value is None, the validated/converted value otherwise.
    Raises ValueError for invalid values.
    """
    if value is None:
        return None

    if field == "timeout":
        try:
            return float(value)
        except (ValueError, TypeError) as err:
            raise ValueError(f"Invalid timeout {value!r} from {where}") from err

    if field == "method":
        if value not in ("signal", "thread"):
            raise ValueError(f"Invalid method {value!r} from {where}")
        return value

    if field in ("func_only", "disable_debugger_detection"):
        if not isinstance(value, bool):
            raise ValueError(f"Invalid {field} value {value!r} from {where}")
        return value

    msg = f"Unknown field {field!r}"
    raise ValueError(msg)


def timeout_sigalrm(item: pytest.Item, settings: Settings) -> None:
    """Dump stack of threads and raise an exception.

    This will output the stacks of any threads other than the
    current to stderr and then raise an AssertionError, thus
    terminating the test.
    """
    if not settings.disable_debugger_detection and is_debugging():
        return
    __tracebackhide__ = True
    nthreads = len(threading.enumerate())
    try:
        terminal = item.config.get_terminal_writer()
        if nthreads > 1:
            terminal.sep("+", title="Timeout")
        dump_stacks(terminal)
        if nthreads > 1:
            terminal.sep("+", title="Timeout")
    except Exception:
        traceback.print_exc()
    pytest.fail(PYTEST_FAILURE_MESSAGE % settings.timeout)


def timeout_timer(item: pytest.Item, settings: Settings) -> None:
    """Dump stack of threads and call os._exit().

    This disables the capturemanager and dumps stdout and stderr.
    Then the stacks are dumped and os._exit(1) is called.
    """
    if not settings.disable_debugger_detection and is_debugging():
        return
    try:
        terminal = item.config.get_terminal_writer()
    except Exception:
        traceback.print_exc()
        os._exit(1)

    try:
        _suspend_and_dump_capture(item, terminal)
    except Exception:
        traceback.print_exc()

    try:
        terminal.sep("+", title="Timeout")
        dump_stacks(terminal)
        terminal.sep("+", title="Timeout")
    except Exception:
        traceback.print_exc()
    finally:
        _flush_and_exit(terminal)


def _suspend_and_dump_capture(item: pytest.Item, terminal: object) -> None:
    """Suspend capture and dump captured output."""
    capman = item.config.pluginmanager.getplugin("capturemanager")
    if capman:
        capman.suspend_global_capture(item)
        stdout, stderr = capman.read_global_capture()
    else:
        stdout, stderr = None, None

    caplog = item.config.pluginmanager.getplugin("_capturelog")
    if caplog and hasattr(item, "capturelog_handler"):
        log = item.capturelog_handler.stream.getvalue()
        if log:
            terminal.sep("~", title="Captured log")
            terminal.write(log)
    if stdout:
        terminal.sep("~", title="Captured stdout")
        terminal.write(stdout)
    if stderr:
        terminal.sep("~", title="Captured stderr")
        terminal.write(stderr)


def _flush_and_exit(terminal: object) -> None:
    """Flush all output streams and exit."""
    terminal.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def dump_stacks(terminal: object) -> None:
    """Dump the stacks of all threads except the current thread."""
    current_ident = threading.current_thread().ident
    for thread_ident, frame in sys._current_frames().items():
        if thread_ident == current_ident:
            continue
        for t in threading.enumerate():
            if t.ident == thread_ident:
                thread_name = t.name
                break
        else:
            thread_name = "<unknown>"
        terminal.sep("~", title=f"Stack of {thread_name} ({thread_ident})")
        terminal.write("".join(traceback.format_stack(frame)))
