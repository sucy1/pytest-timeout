"""Tests for pytest-timeout plugin."""

from __future__ import annotations

import os
import signal
import sys
import time
from typing import TYPE_CHECKING

import pexpect
import pytest

from pytest_timeout import PYTEST_FAILURE_MESSAGE, _suppress_timeout

if TYPE_CHECKING:
    pass

MATCH_FAILURE_MESSAGE = f"*Failed: {PYTEST_FAILURE_MESSAGE}*"
pytest_plugins = "pytester"

have_sigalrm = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"), reason="OS does not have SIGALRM"
)
have_spawn = pytest.mark.skipif(
    not hasattr(pexpect, "spawn"), reason="pexpect does not have spawn"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_timeout_test(
    pytester: pytest.Pytester,
    body: str,
    *,
    args: str = "",
    ini: str | None = None,
    conftest: str | None = None,
) -> pytest.RunResult:
    """Helper to create a test file and run pytest with optional timeout args.

    ``args`` is a whitespace-separated string that will be split into
    individual arguments for ``runpytest_subprocess``.
    """
    pytester.makepyfile(body)
    if ini:
        pytester.makeini(ini)
    if conftest:
        pytester.makeconftest(conftest)
    extra_args = args.split() if args else []
    return pytester.runpytest_subprocess(*extra_args)


def _assert_timed_out(result: pytest.RunResult, *, message: str = "Timeout") -> None:
    """Assert that a test run resulted in a timeout."""
    assert result.ret > 0, f"Expected non-zero exit, got {result.ret}"
    combined = result.stdout.str() + result.stderr.str()
    assert message in combined, f"Expected {message!r} in output:\n{combined}"


def _assert_no_timeout(result: pytest.RunResult) -> None:
    """Assert that a test run completed without timeout."""
    assert result.ret == 0, f"Expected zero exit, got {result.ret}"
    combined = result.stdout.str() + result.stderr.str()
    assert "Timeout" not in combined, f"Unexpected timeout in output:\n{combined}"


# ---------------------------------------------------------------------------
# Header / configuration tests
# ---------------------------------------------------------------------------


class TestHeader:
    def test_header(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester, "def test_x(): pass", args="--timeout=1 --session-timeout=2"
        )
        result.stdout.fnmatch_lines(
            [
                "timeout: 1.0s",
                "timeout method:*",
                "timeout func_only:*",
                "session timeout: 2.0s",
            ]
        )

    def test_marker_help(self, pytester: pytest.Pytester) -> None:
        result = pytester.runpytest_subprocess("--markers")
        result.stdout.fnmatch_lines(["@pytest.mark.timeout(*"])


# ---------------------------------------------------------------------------
# Basic timeout mechanism tests
# ---------------------------------------------------------------------------


class TestBasicTimeout:
    @have_sigalrm
    def test_sigalrm(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
            args="--timeout=1",
        )
        result.stdout.fnmatch_lines([MATCH_FAILURE_MESSAGE % "1.0"])

    def test_thread(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
            args="--timeout=1 --timeout-method=thread",
        )
        result.stdout.fnmatch_lines(
            [
                "*++ Timeout ++*",
                "*~~ Stack of MainThread* ~~*",
                "*File *, line *, in *",
                "*++ Timeout ++*",
            ]
        )
        assert "++ Timeout ++" in result.stdout.lines[-1]

    @pytest.mark.skipif(
        hasattr(sys, "pypy_version_info"), reason="pypy coverage seems broken currently"
    )
    def test_cov(self, pytester: pytest.Pytester) -> None:
        pytest.importorskip("pytest_cov")
        result = _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
            args="--timeout=1 --cov=test_cov --timeout-method=thread",
        )
        result.stdout.fnmatch_lines(
            [
                "*++ Timeout ++*",
                "*~~ Stack of MainThread* ~~*",
                "*File *, line *, in *",
                "*++ Timeout ++*",
            ]
        )
        assert "++ Timeout ++" in result.stdout.lines[-1]

    def test_timeout_env(
        self, pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
        )
        monkeypatch.setitem(os.environ, "PYTEST_TIMEOUT", "1")
        result = pytester.runpytest_subprocess()
        assert result.ret > 0


# ---------------------------------------------------------------------------
# Fixture setup/teardown timeout tests
# ---------------------------------------------------------------------------


class TestFixtureTimeout:
    @pytest.mark.parametrize(
        "meth", [pytest.param("signal", marks=have_sigalrm), "thread"]
    )
    @pytest.mark.parametrize("scope", ["function", "class", "module", "session"])
    def test_fix_setup(self, meth: str, scope: str, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            f"""
            import time, pytest

            class TestFoo:
                @pytest.fixture(scope='{scope}')
                def fix(self):
                    time.sleep(2)

                def test_foo(self, fix):
                    pass
            """,
            args=f"--timeout=1 --timeout-method={meth}",
        )
        _assert_timed_out(result)

    def test_fix_setup_func_only(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            class TestFoo:
                @pytest.fixture
                def fix(self):
                    time.sleep(0.1)

                @pytest.mark.timeout(func_only=True)
                def test_foo(self, fix):
                    pass
            """,
            args="--timeout=1",
        )
        _assert_no_timeout(result)

    @pytest.mark.parametrize(
        "meth", [pytest.param("signal", marks=have_sigalrm), "thread"]
    )
    @pytest.mark.parametrize("scope", ["function", "class", "module", "session"])
    def test_fix_finalizer(
        self, meth: str, scope: str, pytester: pytest.Pytester
    ) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            class TestFoo:
                @pytest.fixture
                def fix(self, request):
                    print('fix setup')
                    def fin():
                        print('fix finaliser')
                        time.sleep(2)
                    request.addfinalizer(fin)

                def test_foo(self, fix):
                    pass
            """,
            args=f"--timeout=1 -s --timeout-method={meth}",
        )
        _assert_timed_out(result)

    def test_fix_finalizer_func_only(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            class TestFoo:
                @pytest.fixture
                def fix(self, request):
                    print('fix setup')
                    def fin():
                        print('fix finaliser')
                        time.sleep(0.1)
                    request.addfinalizer(fin)

                @pytest.mark.timeout(func_only=True)
                def test_foo(self, fix):
                    pass
            """,
            args="--timeout=1 -s",
        )
        _assert_no_timeout(result)


# ---------------------------------------------------------------------------
# Marker tests
# ---------------------------------------------------------------------------


class TestTimeoutMarker:
    @have_sigalrm
    def test_timeout_mark_sigalrm(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.mark.timeout(1)
            def test_foo():
                time.sleep(2)
                assert False
            """,
        )
        result.stdout.fnmatch_lines([MATCH_FAILURE_MESSAGE % "1.0"])

    def test_timeout_mark_timer(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.mark.timeout(1)
            def test_foo():
                time.sleep(2)
            """,
            args="--timeout-method=thread",
        )
        result.stdout.fnmatch_lines(["*++ Timeout ++*"])

    def test_timeout_mark_non_int(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.mark.timeout(0.01)
            def test_foo():
                time.sleep(1)
            """,
            args="--timeout-method=thread",
        )
        result.stdout.fnmatch_lines(["*++ Timeout ++*"])

    @pytest.mark.parametrize(
        ("marker_expr", "expected_error"),
        [
            pytest.param("'foo'", "ValueError", id="non-number-timeout"),
            pytest.param("1, 2", "ValueError", id="extra-args"),
        ],
    )
    def test_timeout_mark_invalid_args(
        self,
        pytester: pytest.Pytester,
        marker_expr: str,
        expected_error: str,
    ) -> None:
        result = _make_timeout_test(
            pytester,
            f"""
            import pytest

            @pytest.mark.timeout({marker_expr})
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines([f"*{expected_error}*"])

    def test_timeout_mark_method_nokw(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.mark.timeout(1, 'thread')
            def test_foo():
                time.sleep(2)
            """,
        )
        result.stdout.fnmatch_lines(["*+ Timeout +*"])

    def test_timeout_mark_noargs(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import pytest

            @pytest.mark.timeout
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines(["*TypeError*"])

    def test_timeout_marker_inheritance(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.mark.timeout(timeout=2)
            class TestFoo:

                @pytest.mark.timeout(timeout=3)
                def test_foo_2(self):
                    time.sleep(2)

                def test_foo_1(self):
                    time.sleep(1)
            """,
            args="--timeout=1 -s",
        )
        _assert_no_timeout(result)


# ---------------------------------------------------------------------------
# Edge-case validation tests (new)
# ---------------------------------------------------------------------------


class TestValidationEdgeCases:
    @pytest.mark.parametrize(
        ("method_value", "expected_error"),
        [
            pytest.param("'invalid_method'", "ValueError", id="invalid-method-string"),
            pytest.param("'SIGALRM'", "ValueError", id="uppercase-method"),
            pytest.param("42", "ValueError", id="numeric-method"),
        ],
    )
    def test_invalid_method_values(
        self,
        pytester: pytest.Pytester,
        method_value: str,
        expected_error: str,
    ) -> None:
        result = _make_timeout_test(
            pytester,
            f"""
            import pytest

            @pytest.mark.timeout(1, method={method_value})
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines([f"*{expected_error}*"])

    @pytest.mark.parametrize(
        ("timeout_value", "expected_error"),
        [
            pytest.param("-1", None, id="negative-timeout-no-trigger"),
            pytest.param("-0.5", None, id="negative-float-no-trigger"),
        ],
    )
    def test_negative_timeout_values(
        self,
        pytester: pytest.Pytester,
        timeout_value: str,
        expected_error: str | None,
    ) -> None:
        """Negative timeouts are parsed but treated as no-timeout.

        The ``is_timeout`` check (``timeout > 0``) means negative values
        are effectively ignored.
        """
        result = _make_timeout_test(
            pytester,
            f"""
            import time, pytest

            @pytest.mark.timeout({timeout_value})
            def test_foo():
                time.sleep(0.1)
            """,
        )
        # Negative timeout means is_timeout is False, so test should pass
        _assert_no_timeout(result)

    def test_func_only_with_marker_and_ini(self, pytester: pytest.Pytester) -> None:
        """func_only from marker should override ini setting."""
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.fixture
            def slow():
                time.sleep(2)

            @pytest.mark.timeout(1.5, func_only=True)
            def test_foo(slow):
                pass
            """,
            ini="[pytest]\ntimeout = 1\ntimeout_func_only = false",
        )
        _assert_no_timeout(result)

    @pytest.mark.parametrize(
        ("func_only_value", "expected_error"),
        [
            pytest.param("'yes'", "ValueError", id="string-func-only"),
            pytest.param("1", "ValueError", id="int-func-only"),
        ],
    )
    def test_invalid_func_only_values(
        self,
        pytester: pytest.Pytester,
        func_only_value: str,
        expected_error: str,
    ) -> None:
        result = _make_timeout_test(
            pytester,
            f"""
            import pytest

            @pytest.mark.timeout(1, func_only={func_only_value})
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines([f"*{expected_error}*"])

    def test_unknown_marker_kwarg(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import pytest

            @pytest.mark.timeout(1, unknown_kwarg=True)
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines(["*TypeError*"])

    def test_duplicate_positional_and_keyword_timeout(
        self, pytester: pytest.Pytester
    ) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import pytest

            @pytest.mark.timeout(1, timeout=2)
            def test_foo():
                pass
            """,
        )
        result.stdout.fnmatch_lines(["*TypeError*", "*Multiple values*"])


# ---------------------------------------------------------------------------
# INI configuration tests
# ---------------------------------------------------------------------------


class TestIniConfig:
    def test_ini_timeout(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
            ini="[pytest]\ntimeout = 1",
        )
        assert result.ret

    def test_ini_timeout_func_only(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.fixture
            def slow():
                time.sleep(2)
            def test_foo(slow):
                pass
            """,
            ini="[pytest]\ntimeout = 1\ntimeout_func_only = true",
        )
        assert result.ret == 0

    def test_ini_timeout_func_only_marker_override(
        self, pytester: pytest.Pytester
    ) -> None:
        result = _make_timeout_test(
            pytester,
            """
            import time, pytest

            @pytest.fixture
            def slow():
                time.sleep(2)
            @pytest.mark.timeout(1.5)
            def test_foo(slow):
                pass
            """,
            ini="[pytest]\ntimeout = 1\ntimeout_func_only = true",
        )
        assert result.ret == 0

    def test_ini_method(self, pytester: pytest.Pytester) -> None:
        result = _make_timeout_test(
            pytester,
            "import time\ndef test_foo(): time.sleep(2)",
            ini="[pytest]\ntimeout = 1\ntimeout_method = thread",
        )
        assert "=== 1 failed in " not in result.outlines[-1]


# ---------------------------------------------------------------------------
# Debugger detection tests
# ---------------------------------------------------------------------------


class TestDebuggerDetection:
    @pytest.mark.parametrize(
        ("debugging_module", "debugging_set_trace"),
        [
            ("pdb", "set_trace()"),
            pytest.param(
                "ipdb",
                "set_trace()",
                marks=pytest.mark.xfail(
                    reason="waiting on https://github.com/pytest-dev/pytest/pull/7207"
                    " to allow proper testing"
                ),
            ),
            pytest.param(
                "pydevd",
                "settrace(port=4678)",
                marks=pytest.mark.xfail(reason="in need of way to setup pydevd server"),
            ),
        ],
    )
    @have_spawn
    def test_suppresses_timeout_when_debugger_is_entered(
        self,
        pytester: pytest.Pytester,
        debugging_module: str,
        debugging_set_trace: str,
    ) -> None:
        p1 = pytester.makepyfile(
            f"""
            import pytest, {debugging_module}

            @pytest.mark.timeout(1)
            def test_foo():
                {debugging_module}.{debugging_set_trace}
            """
        )
        child = pytester.spawn_pytest(str(p1))
        child.expect("test_foo")
        time.sleep(0.2)
        child.send("c\n")
        child.sendeof()
        result = child.read().decode().lower()
        if child.isalive():
            child.terminate(force=True)
        assert "timeout (>1.0s)" not in result
        assert "fail" not in result

    @pytest.mark.parametrize(
        ("debugging_module", "debugging_set_trace"),
        [
            ("pdb", "set_trace()"),
            pytest.param(
                "ipdb",
                "set_trace()",
                marks=pytest.mark.xfail(
                    reason="waiting on https://github.com/pytest-dev/pytest/pull/7207"
                    " to allow proper testing"
                ),
            ),
            pytest.param(
                "pydevd",
                "settrace(port=4678)",
                marks=pytest.mark.xfail(reason="in need of way to setup pydevd server"),
            ),
        ],
    )
    @have_spawn
    def test_disable_debugger_detection_flag(
        self,
        pytester: pytest.Pytester,
        debugging_module: str,
        debugging_set_trace: str,
    ) -> None:
        p1 = pytester.makepyfile(
            f"""
            import pytest, {debugging_module}

            @pytest.mark.timeout(1)
            def test_foo():
                {debugging_module}.{debugging_set_trace}
            """
        )
        child = pytester.spawn_pytest(f"{p1} --timeout-disable-debugger-detection")
        child.expect("test_foo")
        time.sleep(1.2)
        result = child.read().decode().lower()
        if child.isalive():
            child.terminate(force=True)
        assert "timeout (>1.0s)" in result
        assert "fail" in result

    def test_is_debugging(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import pytest_timeout

        assert not pytest_timeout.is_debugging()

        # create a fake module named "custom.pydevd" with a trace function on it
        from types import ModuleType

        module_name = "custom.pydevd"
        module = ModuleType(module_name)
        monkeypatch.setitem(sys.modules, module_name, module)

        def custom_trace(*args: object) -> None:
            pass

        custom_trace.__module__ = module_name
        module.custom_trace = custom_trace

        assert pytest_timeout.is_debugging(custom_trace)

    def test_suppress_timeout_state(self) -> None:
        """Test the _SuppressTimeoutState context manager and methods."""
        assert not _suppress_timeout

        _suppress_timeout.suppress()
        assert _suppress_timeout
        assert _suppress_timeout.suppressed

        _suppress_timeout.reset()
        assert not _suppress_timeout

    def test_suppress_timeout_context_manager(self) -> None:
        """Test using _SuppressTimeoutState as a context manager."""
        assert not _suppress_timeout

        with _suppress_timeout:
            assert _suppress_timeout
            assert _suppress_timeout.suppressed

        assert not _suppress_timeout


# ---------------------------------------------------------------------------
# Plugin interface tests
# ---------------------------------------------------------------------------


class TestPluginInterface:
    def test_plugin_interface(self, pytester: pytest.Pytester) -> None:
        conftest = """
        import pytest

        @pytest.hookimpl(tryfirst=True)
        def pytest_timeout_set_timer(item, settings):
            print()
            print("pytest_timeout_set_timer")
            return True

        @pytest.hookimpl(tryfirst=True)
        def pytest_timeout_cancel_timer(item):
            print()
            print("pytest_timeout_cancel_timer")
            return True
        """
        result = _make_timeout_test(
            pytester,
            """
            import pytest

            @pytest.mark.timeout(1)
            def test_foo():
                pass
            """,
            args="-s",
            conftest=conftest,
        )
        result.stdout.fnmatch_lines(
            [
                "pytest_timeout_set_timer",
                "pytest_timeout_cancel_timer",
            ]
        )


# ---------------------------------------------------------------------------
# Session timeout tests
# ---------------------------------------------------------------------------


class TestSessionTimeout:
    def test_session_timeout(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(
            """
            import time, pytest

            @pytest.fixture()
            def slow_setup_and_teardown():
                time.sleep(1)
                yield
                time.sleep(1)

            def test_one(slow_setup_and_teardown):
                time.sleep(1)

            def test_two(slow_setup_and_teardown):
                time.sleep(1)
            """
        )
        result = pytester.runpytest_subprocess("--session-timeout", "2")
        result.stdout.fnmatch_lines(["*!! session-timeout: 2.0 sec exceeded !!!*"])
        result.assert_outcomes(passed=1)

    def test_ini_session_timeout(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(
            """
            import time

            def test_one():
                time.sleep(2)

            def test_two():
                time.sleep(2)
            """
        )
        pytester.makeini("[pytest]\nsession_timeout = 1")
        result = pytester.runpytest_subprocess()
        result.stdout.fnmatch_lines(["*!! session-timeout: 1.0 sec exceeded !!!*"])
        result.assert_outcomes(passed=1)
