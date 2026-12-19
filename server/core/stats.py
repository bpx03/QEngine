"""Per-request statistics: the [chat] / [messages] log line, llama.cpp-style timings, the step profile."""
import json
import time

import engine_stats
from qe_env import env_str


def _pstats(v):
    v = sorted(v)
    return {"mean": sum(v) / len(v), "p50": v[len(v) // 2], "p90": v[len(v) * 9 // 10], "max": v[-1]}


def prof_write(job):
    """QE_STEP_PROF: per-request step profile (seconds) -> JSONL + one summary line."""
    P = job.prof
    keys = ("step", "ntok", "metrics", "feed", "gap", "detok", "emit")
    cols = {k: [r[i] for r in P] for i, k in enumerate(keys)}
    gaps = [g for g in cols["gap"] if g > 0]
    rec = {"prompt_n": len(job.ids), "gen": job.n, "steps": len(P), "decode_s": time.time() - job.t1,
           "prefill_s": job.t1 - job.t0, "ids": list(job.ids), "cols": cols,
           "sum": {k: _pstats(v) for k, v in cols.items() if v}}
    if gaps:
        rec["sum"]["gap"] = _pstats(gaps)
    with open(env_str("QE_STEP_PROF_FILE", "step_prof.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    S = rec["sum"]
    print(f"[prof] {len(P)} steps, {job.n / len(P):.2f} tok/step | step call mean {S['step']['mean'] * 1e3:.3f} ms "
          f"p90 {S['step']['p90'] * 1e3:.3f} | between steps mean {S.get('gap', S['step'])['mean'] * 1e6:.0f} us "
          f"p90 {S.get('gap', S['step'])['p90'] * 1e6:.0f} (metrics {S['metrics']['mean'] * 1e6:.0f}, feed "
          f"{S['feed']['mean'] * 1e6:.0f} = detok {S['detok']['mean'] * 1e6:.0f} + emit {S['emit']['mean'] * 1e6:.0f} + rest)",
          flush=True)


def think_note(st):
    th = st.get("think")
    if not th or (th["budget"] is None and not th["forced"]):
        return ""
    b = f"/{th['budget']} ({th.get('budget_from') or 'request'})" if th["budget"] is not None else ""
    f = f", forced close ({th['forced']}, {th['forced_tokens']} tokens)" if th["forced"] else ""
    return f" | think {th['tokens']}{b}{f}{' FAILED' if th.get('failed') else ''}"


def timings(st):
    """[api-timings] llama.cpp's `timings` object of a response, every model (#82; first DSV4 only, [dsv4-rel8-timings]):
    prompt_n = the tokens prefilled (the cached ones in cache_n), prompt_ms its wall time (prompt chunks beside other
    requests' decode included), predicted_* the reply; ttft_s (queue wait + prefill) and tok_s as dsv4_app had them.
    The same counters as the [chat] / [stats] log lines (no extra measuring). draft_n / draft_n_accepted (llama.cpp's
    names): the request's speculative drafts (MTP + lookup) from the engine's qe_draft_stats; left out when the engine
    has no draft counters or drafted nothing in this request."""
    pn = max(0, st["prompt_tokens"] - st["cached_tokens"])
    pms, dms, dn = 1000.0 * st["prefill_s"], 1000.0 * st["decode_s"], st["completion_tokens"]
    t = {"cache_n": st["cached_tokens"], "prompt_n": pn, "prompt_ms": round(pms, 3),
         "prompt_per_token_ms": round(pms / pn, 3) if pn else 0.0,
         "prompt_per_second": round(1000.0 * pn / pms, 2) if pms > 0 else 0.0,
         "predicted_n": dn, "predicted_ms": round(dms, 3), "predicted_per_token_ms": round(dms / dn, 3) if dn else 0.0,
         "predicted_per_second": round(1000.0 * dn / dms, 2) if dms > 0 else 0.0,
         "ttft_s": round(st.get("queue_s", 0.0) + st["prefill_s"], 3),
         "tok_s": round(1000.0 * dn / dms, 2) if dms > 0 else 0.0}
    dc = engine_stats.draft_counts(st.get("drafts"))
    if dc:
        t["draft_n"], t["draft_n_accepted"] = dc[1], dc[2]
    return t


def log_stats(kind, st):
    tps = st["completion_tokens"] / max(st["decode_s"], 1e-6)
    pps = (st["prompt_tokens"] - st["cached_tokens"]) / max(st["prefill_s"], 1e-6)
    src = f" from {st['cache_src']}" if st.get("cache_src") else ""
    gr = (f" | grammar {1e6 * st['grammar_s'] / max(st['completion_tokens'], 1):.0f} us/token, "
          f"{st['completion_tokens'] / max(st['grammar_steps'], 1):.2f} tok/step, "
          f"{st['grammar_forced']} forced drafts" if "grammar_s" in st else "")
    print(f"[{kind}] slot {st['slot']} prompt {st['prompt_tokens']} (cached {st['cached_tokens']}{src}, prefill "
          f"{pps:.0f} tok/s) | gen {st['completion_tokens']} @ {tps:.1f} tok/s | {st['finish']}{gr}"
          f"{' | stop trim ' + ('ok' if st['stop_trim'] else 'missed') if 'stop_trim' in st else ''}{think_note(st)}"
          f"{' | tool_choice ' + st['tool_choice'] if st.get('tool_choice') else ''}"
          f"{' | logit_bias ' + str(st['logit_bias']) + ' tokens' if st.get('logit_bias') else ''}",
          flush=True)
    engine_stats.log(st, st.get("drafts"))  # [stats] lines for benchmark log parsers (QE_STATS_LOG=0: off)
