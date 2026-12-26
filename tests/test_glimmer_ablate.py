"""CPU-only tests for Muse Glimmer 1.5 --ablate / GLIMMER_ABLATE CLI & model_profile wiring."""
import contextlib
import io
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

from core.args import parse_args
import model_profile as mp

ok = 0
failed = 0


def check(name, cond, detail=""):
    global ok, failed
    if cond:
        ok += 1
    else:
        failed += 1
        print(f"FAIL: {name}: {detail}")


def test_cli_ablate():
    saved = os.environ.pop("GLIMMER_ABLATE", None)
    try:
        # Default off
        a = parse_args([])
        check("default off", a.ablate == "" and "GLIMMER_ABLATE" not in os.environ, (a.ablate, os.environ.get("GLIMMER_ABLATE")))

        # Path resolves to absolute and exports GLIMMER_ABLATE
        with tempfile.TemporaryDirectory() as td:
            rel = os.path.join(td, "abliteration_edit.safetensors")
            a2 = parse_args(["--ablate", rel])
            expected = os.path.abspath(rel)
            check("ablate sets path and env", a2.ablate == expected and os.environ.get("GLIMMER_ABLATE") == expected,
                  (a2.ablate, os.environ.get("GLIMMER_ABLATE")))

        # Empty --ablate exits with code 2
        for bad_argv in (["--ablate", ""], ["--ablate="], ["--ablate", "   "]):
            code = None
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    parse_args(bad_argv)
                except SystemExit as ex:
                    code = ex.code
            check(f"reject empty {bad_argv}", code == 2, f"exit={code}")
    finally:
        if saved is None:
            os.environ.pop("GLIMMER_ABLATE", None)
        else:
            os.environ["GLIMMER_ABLATE"] = saved


def test_model_profile_knob():
    knob = mp.FLAGS.get("ablate")
    check("knob registered", knob is not None)
    if knob is None:
        return
    a_on = SimpleNamespace(ablate="/tmp/edit.safetensors")
    a_off = SimpleNamespace(ablate="")
    check("when true when set", knob.when(a_on.ablate, a_on) is True)
    check("when false when empty", knob.when(a_off.ablate, a_off) is False)
    check("glimmer allowed", mp.GL in knob.on)
    check("non-glimmer excluded", mp.Q27 not in knob.on and mp.QFN not in knob.on and mp.M5 not in knob.on)


if __name__ == "__main__":
    test_cli_ablate()
    test_model_profile_knob()
    print(f"glimmer_ablate: {ok} of {ok + failed}")
    sys.exit(1 if failed else 0)
