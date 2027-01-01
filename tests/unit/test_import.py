import subprocess
import sys
import textwrap
from pathlib import Path

from helpers import probe_env

ROOT = Path(__file__).resolve().parents[2]
IMPORT_BUDGET_SECONDS = 3.0


def _probe(code: str, timeout: int = 60) -> subprocess.CompletedProcess:
    prelude = textwrap.dedent(
        """
        import socket, sys, time
        def no_net(*a, **k): raise AssertionError("network call at import")
        socket.socket.connect = no_net
        socket.create_connection = no_net
        socket.getaddrinfo = no_net
        """
    )

    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        check=False,
        env=probe_env(),  # no API keys, no PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_import_is_fast_offline_and_side_effect_free():
    r = _probe(
        """
        t = time.perf_counter()
        import python_to_rust.runtime, python_to_rust.porter, python_to_rust.runners
        dt = time.perf_counter() - t
        third_party = [m for m in ("openai", "gradio", "httpx", "requests", "dotenv") if m in sys.modules]
        print(dt, third_party)
        """,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    seconds, third_party = r.stdout.split(" ", 1)
    assert float(seconds) < IMPORT_BUDGET_SECONDS
    assert third_party.strip() == "[]"
    assert r.stderr == ""


def test_import_package_is_fast_offline_and_pulls_no_third_party_modules():
    r = _probe(
        """
        t = time.perf_counter()
        import python_to_rust
        dt = time.perf_counter() - t
        heavy = [m for m in ("openai", "gradio", "dotenv", "httpx") if m in sys.modules]
        print(dt, heavy)
        """
    )
    assert r.returncode == 0, r.stderr
    seconds, heavy = r.stdout.split(" ", 1)
    assert float(seconds) < IMPORT_BUDGET_SECONDS
    assert heavy.strip() == "[]"
    assert r.stderr == ""
    assert callable(__import__("python_to_rust").main)


def test_import_llm_catalog_has_no_side_effects_and_does_not_load_dotenv_or_openai():
    r = _probe(
        """
        import python_to_rust.llm.catalog, python_to_rust.llm, python_to_rust.llm.adapters.openai_chat
        print("dotenv" in sys.modules, "openai" in sys.modules)
        """
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False False"
    assert r.stderr == ""


def test_only_llm_adapters_import_a_vendor_sdk():
    import ast

    vendor_sdks = {"openai", "anthropic", "google", "litellm", "mistralai", "cohere"}
    package = ROOT / "src" / "python_to_rust"
    adapters = package / "llm" / "adapters"
    offenders = []
    for path in sorted(package.rglob("*.py")):
        if adapters in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            if any(n.split(".")[0] in vendor_sdks for n in names):
                offenders.append(str(path.relative_to(package)))
    assert offenders == []


def test_init_has_no_main_block():

    import runpy

    import python_to_rust

    # A leftover `if __name__ == "__main__": main()` would run main() and fail on its relative imports.

    namespace = runpy.run_path(python_to_rust.__file__, run_name="__main__")

    assert callable(namespace["main"])
