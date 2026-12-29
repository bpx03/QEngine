"""Compatibility entry of the QEngine server: `python3 server/app.py ...` (run.sh, Dockerfiles, llama-swap, replica
workers) runs core/app.py main(); `import app` (tests, tools) sees every name the single-file server had.

The server lives in server/core/ (routes, scheduler, generator, job, args, ...), server/formats/ (chat formats behind the
ChatFormat interface) and server/features/ (thinking budget, loop guard, tool_choice, grammar, vision, steering); the
map from each old name to its module is _OWNERS below (server/AGENTS.md). Attribute reads go to that module at the time
of the read, and writes go to it too. A write reaches the server code only for the run-time values read through their
module (TOOL_FORMAT, PARSER, SSE_KEEPALIVE_S, NO_ROOM_S, START_RETRY_S, GEN_TURNS_TOKENS, TURN_KEY_CANON, STOP_ROLLBACK
and the other names a module reads as its own global): other modules hold `from x import NAME` copies of constants and
functions (STEP_PROF, diag, ...), so patching those through `app` does not reach them (patch the module that uses them).
"""
import os

# First, before anything imports numpy: its OpenBLAS pool (one thread per CPU, the server does no BLAS work) would be alive
# at every later environment write: parse_args below and libqflash's constructor (issue #11). A value set by the user stays.
if not os.environ.get("OPENBLAS_NUM_THREADS", "").strip():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import importlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

# numpy at the top level: imported deep inside the package imports (features/tool_choice.py under core.app) it took
# about 17 ms longer (numpy._typing; measured: `import app` median 192 ms vs 175 ms for the single file, same session)
try:
    import numpy  # noqa: E402,F401

    import core.app  # noqa: E402,F401  (loads the whole server, as importing the single file did)
except ModuleNotFoundError as ex:   # the usual reason: a new terminal without the environment of the setup
    if __name__ != "__main__" or (ex.name or "").split(".")[0] not in ("numpy", "fastapi", "uvicorn", "jinja2", "tokenizers", "httpx", "starlette", "llguidance"):
        raise
    sys.exit(f"QEngine: the Python package {ex.name} is missing in {sys.executable}.\nActivate the environment of the setup first (source .venv/bin/activate), "
             "or install the packages: pip install -r requirements.txt")

_MODULES = {  # old module-level names that were imported modules
    'argparse': 'argparse',
    'array': 'array',
    'asyncio': 'asyncio',
    'collections': 'collections',
    'ctypes': 'ctypes',
    'engine_stats': 'engine_stats',
    'faulthandler': 'faulthandler',
    'functools': 'functools',
    'hashlib': 'hashlib',
    'jinja2': 'jinja2',
    'json': 'json',
    'loop_guard': 'features.loop_guard',
    'math': 'math',
    'os': 'os',
    're': 're',
    'shutil': 'shutil',
    'signal': 'signal',
    'subprocess': 'subprocess',
    'sys': 'sys',
    'threading': 'threading',
    'time': 'time',
    'tool_choice': 'features.tool_choice',
    'traceback': 'traceback',
    'uuid': 'uuid',
    'uvicorn': 'uvicorn',
}
_ALIASES = {  # old names that are an attribute of another module (or imported under another name)
    'STEER_DEFAULT': ('features.steering', 'DEFAULT'),
    'datetime': ('datetime', 'datetime'),  # (the class: `from datetime import datetime`)
}
_OWNERS = {  # module -> the old app.py names it holds now
    'core.app': ('build_app', 'DISK_FLUSH_S', 'main', 'ready_line_of', 'serve', 'start_log',),
    'core.args': ('_c_atoi', 'dsv4_flags', 'given_flags', 'INK_CTX_MAX', 'ink_dense8_lines', 'inkling_devices',
        'mixed_default', 'MIXED_MIN_GB', 'model_ctx_limit', 'parse_args', 'replica_count', 'replica_layout',
        'resolve_model_args', 'STATS_DEFAULT',),
    'core.detok': ('_BYTE_OF', '_BYTES', 'Detok', 'logprob_entry', 'logprob_entry_top', 'LpText', 'token_bytes',),
    'core.generator': ('agent_label', 'bg_rearm_after_reply', 'context_line', 'GEN_TURNS_TOKENS', 'Generator',
        'GENERIC', 'HANG_PERSIST_S', 'HANG_PREFILL_TPS', 'HANG_S', 'lcp_len', 'NO_ROOM_S', 'NOPROG_S',
        'NOPROG_STEPS', 'PAUSE_TIMEOUT_S', 'pool_short_line', 'QE_HANG_DIAG_S', 'ROLE', 'START_RETRY_S',),
    'core.job': ('Cancelled', 'Job', 'LP_CHECK', 'LP_CHECK_STATS', 'repetition_period', 'STOP_ROLLBACK',),
    'core.request': ('_MODEL_EFFORT', '_parts_error', 'bad_param', 'CLIENT_EFFORTS', 'content_parts',
        'effort_warning', 'guard_budget', 'image_part', 'InputError', 'is_no_effort', 'KNOWN_EFFORTS',
        'logprob_params', 'model_effort', 'NO_EFFORT', 'OMITTED_NOTE', 'OMITTED_PARTS', 'reasoning_excluded',
        'reply_thinking', 'request_shape_error', 'structured', 'template_kwargs', 'tool_choice_of',
        'UNSUPPORTED_PARTS', 'VisionDown',),
    'core.routes_anthropic': ('anthropic_to_messages', 'anthropic_tools', 'BILLING_RE', 'REASONING',
        'ReasoningMemory',),
    'core.routes_openai': ('openai_messages',),
    'core.runtime': ('_hash7', '_NoProf', '_pc', '_tree_hash', '_version_info', '_win_timer_ms', 'diag', 'diag_dump',
        'DIAG_PATH', 'hard_exit', 'hard_exit_guard', 'KEEPALIVE', 'keepalive_due', 'LOOP_PROF', 'LoopProf',
        'native_stacks', 'REQ_PROF', 'ROOT', 'run_bounded', 'SSE_KEEPALIVE_S', 'stamped', 'STEP_PROF', 'task_states',
        'version_info',),
    'core.scheduler': ('Admission', 'AHEAD_NEAR', 'Ids', 'LONG_SHARE', 'MULTI_MAX', 'PARK_RESERVE',
        'PARK_RESERVE_MULTI', 'PASS_BOUND_CHUNK', 'PAUSE_WAIT', 'QA_SHARE_MIN', 'QA_SHARE_MIN_MULTI', 'QA_TAU',
        'QaSplit',),
    'core.stats': ('_pstats', 'log_stats', 'prof_write', 'think_note', 'timings',),
    'core.stream': ('bad_input', 'Cancel', 'complete', 'fault_events', 'stream_bridge', 'watch_disconnect',),
    'core.turns': ('_canon_call', '_canon_params', '_canon_value', '_TC_BLOCK', '_TC_GLM_P', '_TC_XML', '_TC_XML_P',
        'canon_turn', 'turn_key', 'TURN_KEY_CANON', 'WS',),
    'formats': ('parse_tool_calls', 'PARSER', 'tool_calls_or_text', 'TOOL_FORMAT',),
    'formats.dsml': ('DsmlParser', 'parse_tool_calls_dsml',),
    'formats.glm': ('parse_tool_calls_glm',),
    'formats.qwen': ('_IDENT', '_repair_param_tags', '_TC_PARAM', '_TC_PARAM_NOGT', 'EMPTY_THINK', 'Parser',),
    'formats.template': ('_GenerationTag', 'Template',),
    'formats.tools': ('_canon_json', '_PY_FALSE', '_PY_NONE', '_PY_TRUE', '_schema_types', '_TOOL_HEAD',
        '_tool_props', 'canonical_tools', 'coerce_tool_arg',),
    'agents': ('Tracker',),
    'content_markers': ('escape_out', 'mark', 'Markers', 'OUT_MARK', 'out_marks', 'SENT', 'unmark',),
    'engine': ('drain_logs', 'Engine', 'EngineRefused', 'SequenceFault', 'StartRefused',),
    'fastapi': ('FastAPI', 'Request',),
    'fastapi.responses': ('JSONResponse', 'StreamingResponse',),
    'features.grammar': ('Constraint', 'GrammarError', 'Grammars', 'schema_of', 'TokenLookup',),
    'features.steering': ('resolve_steering',),
    'features.think_budget': ('budget_banner', 'budget_source', 'BudgetError', 'BudgetMap', 'empty_reply',
        'probe_rules', 'request_budget', 'ThinkControl', 'ThinkIds',),
    'model_profile': ('drop_empty_turns', 'DroppedTurnLog', 'engine_caps', 'ignored_settings',
        'merge_leading_system', 'ParamNotes', 'Profile',),
    'qe_env': ('env_float', 'env_int', 'env_str', 'ready_line', 'set_env',),
}
_OWNER = {n: m for m, names in _OWNERS.items() for n in names}


def _target(name):
    if name in _OWNER:
        return importlib.import_module(_OWNER[name]), name
    if name in _ALIASES:
        m, attr = _ALIASES[name]
        return importlib.import_module(m), attr
    return None, None


class _Compat(types.ModuleType):
    def __getattr__(self, name):
        if name in _MODULES:
            return importlib.import_module(_MODULES[name])
        mod, attr = _target(name)
        if mod is None:
            raise AttributeError(f"module 'app' has no attribute {name!r}")
        return getattr(mod, attr)

    def __setattr__(self, name, value):
        mod, attr = _target(name)
        if mod is None:
            super().__setattr__(name, value)
        else:
            setattr(mod, attr, value)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(_OWNER) | set(_ALIASES) | set(_MODULES))


sys.modules[__name__].__class__ = _Compat

if __name__ == "__main__":
    core.app.main()
