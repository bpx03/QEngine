"""One request in the scheduler: start, per-token feed (detokenize, stops, grammar, thinking budget,
logprobs), end checks."""
import re
import threading
import time

from content_markers import mark, unmark
from core.detok import Detok, LpText, logprob_entry, logprob_entry_top
from core.runtime import STEP_PROF, _pc, diag
from core.stats import prof_write
from engine import SequenceFault
import engine_stats
from features import loop_guard, tool_choice
from features.grammar import Constraint, TokenLookup
from features.steering import DEFAULT as STEER_DEFAULT
from features.think_budget import ThinkControl, empty_reply
import formats
from formats.dsml import DsmlParser
from formats.qwen import Parser, call_blocks, whole_tag
from qe_env import env_int


def repetition_period(ids, max_period=200, min_span=600, min_reps=5):
    """Period p of a degenerate loop at the end of ids (the last max(min_span, min_reps * p)
    tokens repeat with period p), else 0. Real text (even lists, tables, code) does not repeat
    exactly that long."""
    n = len(ids)
    for p in range(1, max_period + 1):
        span = max(min_span, min_reps * p)
        if span + p > n:
            break
        if ids[n - span:] == ids[n - span - p:n - p]:
            return p
    return 0


STOP_ROLLBACK = env_int("QE_STOP_ROLLBACK", 2)
# (debug) [q4-logprobs-batch] batched entries vs the full rows: FLASH_LP_CHECK=1 turns on both the engine's full-row copy and
# this check (review L5: one name)
LP_CHECK = env_int("FLASH_LP_CHECK", 0) != 0
LP_CHECK_STATS = [0, 0.0, 0]


class Job:
    """One generation request driven by the scheduler thread."""

    text_mk = ""  # the reply with the real tag tokens marked (server/content_markers.py); text_all: the text itself
    eos_end = False  # the model ended the reply itself
    end_tok = None   # the end token it ended with (model_ended)
    end_open = False  # that token may be the engine's own (end_source "either"): an open call in the reply is a cut one
    step_n = 0       # feed_lp: the tokens of the step that is fed one by one
    stop_sent = 0  # stop sequences: the length of text_all that went to the client (stop_scan)
    answer_at = 0  # stop sequences match from here; None: a guard-opened thinking turn whose answer has not begun (stop_from)
    answer_max = None  # a guard-opened thinking turn: the client's max_tokens, for the answer alone
    tool_banned = False  # [tool-choice-ban] tool_choice none through the engine's static ban (begin_start)
    guide = None  # [gl15-srv-guide] the constraint while a message body runs without masks (guide_step)
    tool_hold = False  # tool_choice required / named: client stops wait until the forced call is complete (stop_from)
    cut_think = (False, True)  # tool_choice none, no grammar tier, no ThinkControl: (inside <think>, no answer yet)
    bias = None  # [logit-bias] the reply's logit_bias.BiasMap (the request's on top of the server default), None: none
    lp = None  # OpenAI logprobs: top_logprobs of each token, None: off (no engine or token work at all)
    due = False  # [gl15-img-again] out of the queue: its thread decodes images that the start needs after all (Generator.bring_images)
    lp_row = 0  # logprobs: the row of the token being fed

    def n_out(self):
        """Generated tokens as usage reports them: the reply's tokens plus the end token the model generated (EOS /
        <|im_end|>, as vLLM counts it; DECISIONS 11-14). Not when the reply ended by length, a stop string, a tool call
        cut or the server's own stops: no end token was generated; structured output that ends when its grammar
        completes counts none either (vLLM would sample one more step). self.n stays the reply's text tokens
        (max_tokens, trims, context checks)."""
        return self.n + (1 if self.eos_end and not self.cut else 0)

    def __init__(self, gen, ids, p, on_text, cancelled, affinity):
        self.gen, self.ids, self.p, self.on_text, self.cancelled = gen, ids, p, on_text, cancelled
        self.affinity = affinity
        self.lp = p.get("logprobs")
        d = getattr(gen, "bias_default", None)  # (no request map: the server default, on every route)
        self.bias = p["logit_bias"] if "logit_bias" in p else d.bias if d is not None else None
        if not getattr(gen.engine, "bias_mode", ""):
            self.bias = None  # (an engine without it: logged at the start / by ParamNotes)
        self.lp_more = False  # step_logprobs: more tokens of the same step follow the one being fed
        self.limit_due = False  # (review L2) the engine limit after </think>, due after the step's last token
        self.lpb = False  # [q4-logprobs-batch] its logprobs come from batched steps (Job.lpb_switch)
        self.grammar, self.grammar_s, self.gsteps = None, 0.0, 0  # structured output (begin_start)
        self.glk = None  # TokenLookup of a constrained reply (grammar.py)
        # [q4-tc-batch] tool_choice required / named under the think ban: the automaton tracked on the host (Constraint
        # over a ToolMatcher, never handed to the engine), the forced header's tokens still to come (None: none in flight)
        self.tcb, self.tcb_left = None, None
        self.done = threading.Event()
        self.error, self.stats, self.slot = None, None, -1
        self.penalty, self.guarded = None, 0  # (presence, frequency) in force; loop guard: repeated turns before
        self.finished = False
        self.t_enq, self.est, self.t_est = time.time(), None, 0.0  # scheduler: prefill-cost estimate
        self.cut_at = None  # prefill position at the last cut-in by a short request (fairness)
        self.round_tok = 0  # prompt tokens of the cut-in round in progress on this (long) prompt
        # the main-thread label (server/agents.py): logs, /api/stats and the CACHE_PARTIAL check only. Neither the
        # scheduler nor the engines order by it (no main-thread priority, user decision 2026-11-12)
        info = getattr(ids, "agent", None)
        self.prio = 2 if (gen.agents.is_main_now(info) if info is not None
                          else getattr(ids, "label", "") == "main agent") else 1
        self.prof, self.prof_detok, self.prof_emit = [], 0.0, 0.0  # QE_STEP_PROF

    def begin_start(self):
        g, e, p = self.gen, self.gen.engine, self.p
        # values the client does not send (Claude Code sends none): the model card's for this reply's mode, or
        # --temperature / --top-p / ... Sampling at temperature 1 without them (top_p 1, top_k 40) lets tail tokens
        # break tool-call syntax.
        d = g.sampling_defaults[bool(p.get("thinking", True))]
        temp = p.get("temperature")
        temp = d["temperature"] if temp is None else temp
        # an explicit 0 is a value, only a missing one takes the default; top_k 0 = no top-k cut (the engine's candidate
        # list: 27B / Flash-Next / DSV4 64, the others the full vocabulary); top_p <= 0 = only the top token: greedy
        # (every engine reads top_p <= 0 as "no top-p cut", so it becomes temperature 0 here)
        top_p, top_k, min_p = (d[k] if p.get(k) is None else p[k] for k in ("top_p", "top_k", "min_p"))
        if float(top_p) <= 0:
            temp = 0
        self.max_new = p.get("max_tokens") or (e.max_t - len(self.ids) - 16)
        self.stops = [s for s in (p.get("stop") or []) if s]
        self.t0 = time.time()
        g.metrics.prefill_start(self)
        e.set_steering(*p.get("steering_sel", STEER_DEFAULT))  # this request's steering (keys the cached prefixes)
        self.slot = e.start_begin(self.ids, g.args.mtp_k, self.affinity, g.system_end(self.ids),
                                  getattr(self.ids, "mm", None))
        flag = getattr(self.cancelled, "flag", None)
        if flag is not None and hasattr(e, "set_abort_flag"):  # [srv-disconnect] DSV4: the cancel stops a prefill inside its call
            e.set_abort_flag(self.slot, flag)
        if p.get("cache_prompt") is False and hasattr(e, "set_no_cache"):  # [shared-srv] DSV4: no reuse for this request
            e.set_no_cache(self.slot)
        if hasattr(e, "set_trim"):  # DSV4 [dsv4-srv-stop]: no stop trim in thinking mode without tools (the next turn drops
            e.set_trim(self.slot, not (p.get("thinking") and not p.get("has_tools")))  # the reasoning: the snapshot serves it)
        self.pf0 = max(e.prefill_pos(self.slot), 0)  # rows cached at the start (live prefill progress: Generator.pf_progress)
        # after start_begin: the engine applies sampling parameters to its current slot, which
        # is this request's only now (before, they landed on whichever sequence was current)
        # presence / frequency penalty: the request's, else the server default for sampled requests (greedy ones
        # stay greedy: deterministic checks); the loop guard raises presence and seeds it with the repeated reply
        pres, freq = p.get("presence_penalty"), p.get("frequency_penalty")
        explicit = pres is not None or freq is not None
        pres = float(pres if pres is not None else (d["presence_penalty"] if temp > 0 else 0.0))
        freq = float(freq if freq is not None else (getattr(g.args, "frequency_penalty", 0.0) if temp > 0 else 0.0))
        guard = getattr(self.ids, "guard", None)
        seed = []
        if guard is not None:
            pres = max(pres, guard["presence"])
            seed = loop_guard.last_reply_tokens(self.ids, g.im_start, g.asst_ids, g.im_end, g.special_min, g.ws_ids)
        can_pen = not getattr(g.profile, "is_gptoss", False) or "qe_set_penalty" in getattr(e, "fns", ())
        if temp <= 0 and (pres or freq) and (explicit or guard is not None) and can_pen:
            # greedy with a penalty: the penalised argmax ([gptoss-rel1] not on an engine without penalties: the
            # top_k = 1 path would only make the reply slower, filtered sampling takes the full head)
            temp, top_p, top_k, min_p = 1.0, 1.0, 1, 0.0
        # an explicit seed is kept, 0 included (`or` replaced seed 0 with a time seed); the GLM engine takes 0 for "a
        # random seed": an explicit 0 goes there as another fixed value, so seed 0 repeats there too
        seed_v = p.get("seed")
        seed_v = int(time.time() * 1e6) if seed_v is None else int(seed_v)
        if seed_v == 0 and getattr(g.profile, "is_glm", False):
            seed_v = 0x9E3779B97F4A7C15
        e.set_sampling(temp, top_p, top_k, min_p, seed_v)
        self.penalty = (pres, freq) if temp > 0 and (pres or freq) else None
        if self.penalty and not e.set_penalty(pres, freq, seed):
            self.penalty = None
        if guard is not None:
            e.set_no_lookup(self.slot, True)
            self.guarded = guard["turns"]
            g.guard_note(dict(guard, seed=len(seed)))
        e.set_prio(self.slot, self.prio)
        if self.bias is not None and not e.set_logit_bias(self.slot, self.bias):  # (before the tool ban and the masks)
            raise SequenceFault("the engine refused the request's logit_bias (no memory for its table?); see the server log")
        self.grammar = self.p.get("grammar")
        tcs = self.p.get("tool_choice")
        self.tool_banned = False
        self.tcb, self.tcb_left = None, None
        self.guide = None
        if self.grammar is None and tcs and not tcs.get("cut") and g.tool_tier is not None:
            if tcs["mode"] == tool_choice.NONE and g.tool_ban and self.lp is None:
                # tool_choice none: the engine never picks <tool_call> for this reply (static ban, set per start after
                # start_begin, which clears it); the slot stays batched, runs ahead and keeps its drafts
                e.ban_tokens(self.slot, g.tool_tier.none_ids())
                self.tool_banned = True
            else:
                # tool_choice none (with logprobs, or no engine ban) / required / named (server/tool_choice.py): a fresh
                # automaton per start, through the grammar path; it knows from the prompt whether the reply opens
                # inside <think>
                opens = g.think_ids.ok and g.think_ids.open_at_end(self.ids, g.im_start)
                m = g.tool_tier.matcher(tcs, opens)
                if (tcs["mode"] == tool_choice.REQUIRED and m.state == tool_choice.S_THINK and g.tool_think_ban
                        and self.lp is None and e.cut_after(self.slot, g.think_ids.end)):
                    # [q4-tc-batch] the thinking under the static ban (the think state's mask is static), the step cut at
                    # the model's own </think>; the header is forced from there (tcb_after)
                    e.ban_tokens(self.slot, sorted(g.tool_tier.blocked_think - {None}))
                    self.tool_banned = True
                    self.tcb, self.tcb_left = Constraint(m, sorted(g.eos)), None
                else:
                    self.grammar = Constraint(m, sorted(g.eos))
        self.grammar_s = 0.0
        if self.grammar is not None:  # constrained from the first token on (prompt's last chunk)
            tg = time.perf_counter()
            self.grammar.fill(e.mask_buffer(self.slot)[0])
            e.constrain(self.slot, True)
            if self.lp is None and hasattr(e, "set_check"):   # [dsv4-rel8-optgram] DSV4: constrained DSpark passes
                e.set_check(self.slot, self.grammar.legal_prefix)
            self.grammar_s += time.perf_counter() - tg
        if self.lp is not None:  # the raw logits per token: a constrained slot with every token allowed (engine.capture_logits)
            if self.grammar is None and e.has("grammar"):
                e.mask_buffer(self.slot).fill(0xFFFFFFFF)
                e.constrain(self.slot, True)
            e.capture_logits(self.slot)
            self.lp_mode = "reasoning" if p["thinking"] else "content"  # (as Parser)
            self.lp_lead, self.lp_fresh, self.lp_held, self.lp_out = False, True, [], []

    def lp_token(self, t):
        """The entry of a reply token that goes to choices[].logprobs.content, else None: OpenAI has no field for reasoning
        or tool-call tokens. By token ids, as Parser by the marked tags: <think> .. </think> and the newlines after it, a
        real <tool_call> and all that follows."""
        g = self.gen
        ti = g.think_ids
        if getattr(ti, "harmony", False):  # [srv-gptoss-think] entries for the final channel's body tokens only
            if getattr(self, "lp_hs", None) is None:
                self.lp_hs = ti.tracker(self.ids)
            self.lp_hs.feed([t])
            if not self.lp_hs.last_final:
                return None
            return self.lp_entry(t, warn=False)
        if self.lp_mode == "tool":
            return None
        if self.lp_mode == "reasoning":
            if t == ti.end:
                self.lp_mode, self.lp_lead, self.lp_fresh = "content", True, True
            return None
        if self.lp_fresh and t == ti.start:
            self.lp_mode = "reasoning"
            return None
        if t == g.tok.token_to_id("<tool_call>"):
            self.lp_mode = "tool"
            return None
        text = g.tok.decode([t], skip_special_tokens=False)
        if self.lp_lead and not text.strip("\n"):
            return None
        self.lp_lead = False
        if text.strip():
            self.lp_fresh = False
        return self.lp_entry(t)

    def lp_entry(self, t, warn=True):
        """The logprobs entry of emitted token t from row lp_row of the slot's last step: a batched step's device
        reduction ([q4-logprobs-batch]) or the constrained step's full row."""
        g = self.gen
        if self.lpb:
            r = g.engine.logits_top(self.slot, self.lp_row)
            if r is False:
                print(f"WARNING logprobs: no batched row {self.lp_row} for token {t}: no entry", flush=True)
                return None
            if r is not None:
                ent = logprob_entry_top(g.tok, r, t, self.lp)
                if LP_CHECK:  # (debug, engine FLASH_LP_CHECK=1: the same row in full through the log-softmax above)
                    x = g.engine.logits_row(self.slot, self.lp_row) if self.lp_row < 8 else None
                    if x is not None:
                        ref = logprob_entry(g.tok, x, t, self.lp)
                        d = max([abs(ent["logprob"] - ref["logprob"])] +
                                [abs(a["logprob"] - b["logprob"]) for a, b in zip(ent["top_logprobs"], ref["top_logprobs"])])
                        same = [a["token"] for a in ent["top_logprobs"]] == [b["token"] for b in ref["top_logprobs"]]
                        st = LP_CHECK_STATS
                        st[0] += 1; st[1] = max(st[1], d); st[2] += 0 if same else 1
                        if st[0] % 50 == 0 or not same:
                            print(f"[lp-check] {st[0]} entries: max |logprob diff| {st[1]:.3g}, top lists differing {st[2]}", flush=True)
                return ent
        x = g.engine.logits_row(self.slot, self.lp_row)
        if x is None:
            if warn:
                print(f"WARNING logprobs: no row {self.lp_row} for token {t}: no entry", flush=True)
            return None
        return logprob_entry(g.tok, x, t, self.lp)

    def lpb_switch(self):
        """[q4-logprobs-batch] a logprobs reply (no grammar, no forced tokens in flight) leaves the constrained single
        path: it steps in the batched launch with the others and the engine reduces its rows' logits on the device
        (qe_logits_batched). False: the engine keeps it constrained (old path: stepped alone)."""
        # ([logit-bias] a biased reply's token may lie outside the raw top 64 the batched reduction keeps: full rows)
        if (self.lp is None or self.finished or self.grammar is not None or self.tcb is not None or self.bias is not None
                or (self.tc is not None and self.tc.fz is not None)):
            self.lpb = False  # (review L6: the caller constrains it again)
            return False
        f = getattr(self.gen.engine, "logits_batched", None)
        self.lpb = bool(f is not None and f(self.slot))
        return self.lpb

    def lp_attach(self, s, entry):
        """Entries go with the text that reached the client: an entry whose token ends past a stop's cut, or in text held
        back for a stop that may still come, waits (and past the cut never goes)."""
        end = len(self.text_all)
        if entry is not None:
            self.lp_held.append((entry, end))
        sent = self.stop_sent if self.stops else end
        while self.lp_held and self.lp_held[0][1] <= sent:
            self.lp_out.append(self.lp_held.pop(0)[0])
        if s and self.lp_out:
            s = LpText(s)
            s.lp, self.lp_out = self.lp_out, []
        return s

    def finish_start(self):
        """The prompt is prefilled: first token, then this job decodes with the others."""
        g, e = self.gen, self.gen.engine
        first, self.reused, self.slot = e.start_finish(self.slot)
        self.ds0 = g.dstats.read(self.slot)  # draft counters of the slot (engine_stats: the per-request stats line)
        # max_tokens in the engine: an MTP step accepting drafts past it would leave tokens in the
        # slot that the reply does not have, and the next turn would miss the live end (resume
        # from the prompt-end checkpoint and recompute the whole reply)
        guard = getattr(self.ids, "guard", None)
        if guard and guard.get("think") and self.p.get("max_tokens") and g.think_ids.ok:
            # the client sized max_tokens for an answer and never asked for reasoning: those tokens come on top (as far
            # as the context has room: ThinkControl plans its close from max_new, not from the slot, so the limit must
            # not pass the slot end, or the reply ends there inside <think>)
            self.answer_max = self.max_new
            room = e.slots[self.slot] - len(self.ids) - 8
            top = self.max_new + self.p["think_budget"] + g.think_ids.wrap_max
            self.max_new = min(top, room) if room > 0 else self.max_new
        e.set_limit(self.slot, self.max_new - 1)
        if self.p.get("ignore_eos") and hasattr(e, "set_ignore_eos"):  # review r25-M2 (GLM: no EOS cut in the steps)
            e.set_ignore_eos(self.slot, True)
        # stop sequences: the reply is cut where its stop starts; the engine undoes the accepted
        # tokens past it (trim) when no step ran since, so the next turn resumes from the cut reply's
        # end. A step is queued ahead only while no stop can start before the step in flight's
        # last token (stop_risk; QE_STOP_ROLLBACK=1: never ahead, 0: off)
        self.keep = None
        if self.stops and STOP_ROLLBACK:
            e.watch_stops(self.slot)
        self.copied = e.last_copied()
        self.src = "archive" if e.last_from_archive() else ("other slot" if self.copied else "")
        if self.cache_lost():
            n = len(self.ids)
            diag("CACHE_PARTIAL", f"slot {self.slot} prompt {n} cached {self.reused} ({100 * self.reused // n} %, "
                 f"src {self.src or 'none'}, {'main thread' if self.prio >= 2 else 'prio %d' % self.prio}), "
                 f"the conversation's last request ended at {self.ids.agent.conv.end}")
        g.cur_slot = self.slot
        self.t1 = time.time()
        g.metrics.prefill_done(self)
        # off the scheduler thread and half a second later: long prompts take ms, and another thread's work holds up the reply's
        # first steps too (the GIL)
        def check(cand=None if getattr(self.ids, "mm", None) else g.recent_turns(self)):
            try:
                g.head_changed(self)
                if cand is not None:
                    g.check_reuse(self, cand)
            except Exception as ex:
                print(f"check_reuse: {ex!r}", flush=True)
        later = threading.Timer(0.5, check)
        later.daemon = True
        later.start()
        self.det = Detok(g.tok, g.marks.out if getattr(g, "marks", None) is not None else None)  # (tags marked)
        self.n, self.finish, self.text_all, self.cut = 0, "length", "", False
        self.text_mk = ""
        self.loop_checked = 0
        self.tc = None  # thinking state / forced close (server/think_budget.py)
        if g.think_ids.ok and g.think_ids.open_at_end(self.ids, g.im_start):
            self.tc = ThinkControl(self, self.p.get("think_budget"), g.think_ids, g.can_force,
                                   self.p.get("think_budget_src"))
        if guard and guard.get("think") and self.tc is not None:  # (also without a client max_tokens)
            self.answer_at = None
        elif getattr(getattr(g, "profile", None), "is_gptoss", False):  # harmony: client stops match the final channel only (stop_from)
            self.answer_at = None
        elif getattr(getattr(g, "profile", None), "is_inkling", False):  # Inkling: the content messages only (stop_from)
            self.answer_at = None
        elif formats.active().stop_spans is not None:
            self.answer_at = None
        elif self.tc is not None and getattr(getattr(g, "profile", None), "is_dsv4", False):
            # DSV4 (dsv4_app's [dsv4-srv-stop] rule): client stops match the answer only, never the reasoning
            self.answer_at = None
        self.cut_think = (False, g.think_ids.ok)  # tool_choice none without the grammar tier and without ThinkControl
        # tool_choice required / named (review L2): a client stop ("\n\n", "\n") must not cut the thinking or the forced
        # call header (the reply would end with no call); stops match from the end of the header on (stop_from)
        # (DSV4: never; its calls are text, dsml_spans keeps stops out of the block, review rel8 L8)
        self.tool_hold = bool(self.stops) and isinstance(getattr(self.grammar or self.tcb, "m", None), tool_choice.ToolMatcher) \
            and (self.p.get("tool_choice") or {}).get("mode") == tool_choice.REQUIRED and formats.TOOL_FORMAT != "dsml"
        self.feed([first])
        if self.lp is not None:  # (the first token's entry came from the prompt end's full row)
            self.lpb_switch()

    def feed(self, pending, prefill=False):
        """A step's tokens (prefill: the token a prefill sampled, so the model's, never a made-up end)."""
        if self.finished:
            return
        g = self.gen
        stop_now = False
        alone = self.n > 0 and not prefill and max(len(pending), self.step_n) == 1  # a step of one token (end_source)
        pending = pending[:max(0, self.max_new - self.n)]  # a step may overshoot max_tokens
        gdone = False
        if self.tcb is not None and pending:  # [q4-tc-batch] the host-tracked tool_choice automaton
            pending, gdone = self.tcb_feed(pending)
        if self.guide is not None and pending:  # [gl15-srv-guide] in a message body, no masks
            pending, gdone = self.guide_feed(pending)
        elif self.grammar is not None and pending and self.guided():  # its headers
            tg = time.perf_counter()
            pending, gdone = self.guide_step(pending)
            self.grammar_s += time.perf_counter() - tg
        elif self.grammar is not None and pending:  # advance the grammar, then the next step's mask
            tg = time.perf_counter()
            c, ok = self.grammar, []
            for t in pending:
                if t in g.eos:  # only allowed by the mask once the grammar accepts
                    ok.append(t)
                    break
                if not c.consume(t):
                    print(f"structured output: grammar rejected token {t}: {c.error}", flush=True)
                    gdone = True
                    break
                ok.append(t)
                if c.done():  # complete: end the turn without another step
                    gdone = True
                    break
                if getattr(c, "released", None) is not None and c.released():
                    # (optgram review L3) the forced header is complete: the step's later tokens are free text, never
                    # run through the matcher (a mixed trie node would refuse them)
                    ok.extend(pending[len(ok):])
                    break
            pending = ok
            self.gsteps += 1
            if self.glk is None:  # token history for lookup drafts (prompt + emitted so far)
                self.glk = TokenLookup(list(self.ids) + list(self.det.ids), g.image_pad)
            self.glk.append(ok)
            if not gdone and getattr(c, "released", None) is not None and c.released():
                # tool_choice: the forced call header is complete, the arguments decode freely (as after a forced
                # close of <think>: unconstrained, or with logprobs constrained with every token allowed)
                self.grammar_s += time.perf_counter() - tg
                self.release_grammar()
            elif not gdone:
                # drafts for the next step: forced tokens / lookup / the grammar-valid model drafts
                e = g.engine
                c.plan(e.spec_io(self.slot), e.mask_buffer(self.slot), g.args.mtp_k, self.glk)
            if self.grammar is not None:
                self.grammar_s += time.perf_counter() - tg
        cut_call = (self.p.get("tool_choice") or {}).get("cut") and not self.p.get("ignore_eos")
        # (a block the model re-opens: as ThinkControl.track; without one, a reply that starts outside <think>, as Parser)
        think_open, think_fresh = ((self.tc.open, self.tc.fresh) if self.tc is not None else self.cut_think) \
            if cut_call else (False, False)
        for i, t in enumerate(pending):
            if cut_call:  # tool_choice none without the grammar tier: the reply ends at a call in the answer
                if think_open:
                    think_open = t != g.think_ids.end
                elif think_fresh and t == g.think_ids.start:  # re-opened <think> (review L8): a call in it stays reasoning
                    think_open = True
                elif t == g.tool_tier_call:
                    print(f"tool_choice none: the reply ends at the tool call the model began after {self.n + i} "
                          f"tokens (no grammar tier to mask it)", flush=True)
                    self.finish, stop_now = "stop", True
                    pending = pending[:i]
                    break
                elif think_fresh and not g.think_ids.is_space(t):
                    think_fresh = False
            if cut_call and self.tc is None:
                self.cut_think = (think_open, think_fresh)
            if t in g.eos and not self.p.get("ignore_eos"):
                src = self.end_source(t, alone)
                if src != "model":
                    print(f"slot {self.slot}: <|endoftext|> alone in a step after {self.n + i} tokens (prompt {len(self.ids)}): "
                          f"{'no KV room left, finish_reason length' if src == 'engine' else 'written by the model or no KV room'}",
                          flush=True)
                if src == "engine":  # the reply was cut, as at max_tokens
                    self.finish, stop_now = "length", True
                else:
                    self.finish, stop_now = "stop", True
                    self.eos_end, self.end_tok, self.end_open = True, t, src == "either"
                pending = pending[:i]
                break
            if t == g.im_start and not self.p.get("ignore_eos"):
                # <|im_start|> is never valid inside a reply: the model skipped <|im_end|> and began a
                # turn of its own (seen at 130K+ contexts). End the turn here: the client gets the reply
                # so far, cleanly closed, instead of a hallucinated user / tool turn. (Markers quoted in
                # the prompt's content are plain text since issue #7, so the model does not copy this
                # token from there.) The log line shows the turn's first and last 16 tokens.
                turn = list(self.det.ids) + list(pending[:i])
                dec = lambda x: g.tok.decode(x, skip_special_tokens=False)  # noqa: E731
                print(f"stopping at a generated <|im_start|> after {self.n + i} tokens (prompt {len(self.ids)}): "
                      f"turn starts {dec(turn[:16])!r}, ends {dec(turn[-16:]) if len(turn) > 16 else ''!r}",
                      flush=True)
                diag("IM_START_STOP", f"slot {self.slot} prompt {len(self.ids)} after {self.n + i} tokens: "
                     f"head {dec(turn[:16])!r} tail {dec(turn[-16:])!r}")
                self.finish, stop_now = "stop", True
                pending = pending[:i]
                break
        self.n += len(pending)
        entry = self.lp_token(pending[0]) if self.lp is not None and pending else None
        if self.lp is not None and len(pending) > 1 and getattr(self, "lp_hs", None) is not None:
            self.lp_hs.feed(pending[1:])  # (harmony: the channel tracker sees every token of the step, review srv L10)
        if self.tc is not None:
            self.tc.track(pending)
            # (harmony: the reply's first header comes before its analysis opens: not "done" yet; review M5)
            hs = getattr(self.tc, "hs", None)
            first_hdr = hs is not None and hs.state == "hdr" and hs.fresh
            if self.answer_max is not None and not self.tc.open and not first_hdr:  # thinking done: max_tokens for the answer from here
                self.max_new = min(self.max_new, self.tc.n + 1 + self.answer_max)
                self.answer_max = None
                # the engine's limit follows (review 2 L5): a reply that ends by length leaves no verified drafts past
                # its end in the slot, so the next turn resumes from the live end. ([q4-logprobs-batch] review L2) a
                # logprobs reply fed one token at a time: after the step's last token (the engine counted the whole step)
                if getattr(self, "lp_more", False):
                    self.limit_due = True
                else:
                    g.engine.set_limit(self.slot, max(0, self.max_new - self.n))
        if STEP_PROF:
            q0 = _pc()
        s = self.det.push(pending) if pending else ""  # (parser tags marked: server/content_markers.py)
        if not stop_now and g.args.loop_guard_tokens and not self.p.get("ignore_eos") and self.n - self.loop_checked >= 64:
            self.loop_checked = self.n
            p = repetition_period(self.det.ids, min_span=g.args.loop_guard_tokens)
            if p:  # degenerate loop: end the turn instead of streaming up to max_tokens of it
                print(f"stopping a repetition loop (period {p} tokens) after {self.n} tokens", flush=True)
                self.finish, stop_now = "stop", True
        if stop_now or gdone or self.n >= self.max_new or len(self.ids) + self.n + 8 >= g.engine.slots[self.slot]:
            s += self.det.flush()  # the last text of the reply, whichever step it arrived in
        if STEP_PROF:
            self.prof_detok += _pc() - q0
        if self.stops:
            s, cut = self.stop_scan(s, stop_now or gdone or self.n >= self.max_new or
                                    len(self.ids) + self.n + 8 >= g.engine.slots[self.slot])
            if cut >= 0:
                if STOP_ROLLBACK:
                    self.keep = self.kept_tokens(self.text_all[:cut])
                self.finish, stop_now = "stop", True
                self.cut = True
        elif s:
            self.text_all += unmark(s)  # the text itself (stops); on_text gets the marked text
            self.text_mk += s
        if self.lp is not None:
            s = self.lp_attach(s, entry)
        if s:
            if STEP_PROF:
                q0 = _pc()
            self.on_text(s)
            if STEP_PROF:
                self.prof_emit += _pc() - q0
        if gdone and not stop_now:
            self.finish, stop_now = "stop", True
        c = self.grammar if self.grammar is not None else self.tcb if self.tcb is not None else self.guide
        if stop_now and c is not None and not self.cut and (c.error is not None or not (
                c.done() or (self.finish == "stop" and c.accepting()))):
            # structured output ended before its grammar was complete (loop guard, rejected token):
            # the JSON is cut off, so say "length" (clients retry / raise) and never "stop"
            why = c.error.splitlines()[0] if c.error else "loop guard" if self.finish == "stop" else self.finish
            m = getattr(c, "m", None)
            what = "tool_choice: the required call was not made" if getattr(m, "forces_call", isinstance(m, tool_choice.ToolMatcher)) \
                else "structured output: incomplete"
            print(f"{what} after {self.n} tokens ({why}), finish_reason length", flush=True)
            self.finish = "length"
        if (stop_now or self.n >= self.max_new or
                len(self.ids) + self.n + 8 >= g.engine.slots[self.slot]):
            self.finished = True
        if getattr(self, "limit_due", False) and not self.finished and not getattr(self, "lp_more", False):  # (review L2)
            self.limit_due = False
            g.engine.set_limit(self.slot, max(0, self.max_new - self.n))
        if not self.finished and self.tc is not None and not (getattr(self, "lp_more", False) and self.tc.fz is None):
            # a forced close of <think> in flight, or one due now (budget / answer tail). A logprobs reply is fed one token
            # at a time (step_logprobs): a close is started only after the step's last token, never between tokens the
            # same step already emitted (they would be checked against the close: "failed after 0 of N tokens")
            self.tc.after(pending)
        if self.tcb is not None and not self.finished:
            self.tcb_after(len(pending))

    def tcb_feed(self, pending):
        """[q4-tc-batch] Advance the host-tracked tool_choice automaton by a step's tokens: (tokens kept, ended). The
        engine never emits a refused one (the ban in <think>, forced header tokens after it); the header complete: the
        automaton is dropped and the rest of the step is free text (as release_grammar)."""
        c, ok = self.tcb, []
        for i, t in enumerate(pending):
            if not c.consume(t):
                print(f"tool_choice: token {t} refused (automaton state {c.m.state}): {c.error}", flush=True)
                return ok, True
            ok.append(t)
            if c.released():
                ok.extend(pending[i + 1:])
                self.tcb_done()
                break
        return ok, False

    def tcb_done(self):
        e = self.gen.engine
        if self.tcb_left is None:  # (never forced: the ban / cut are still on)
            e.ban_tokens(self.slot, [])
            e.cut_after(self.slot, -1)
        self.tcb, self.tcb_left = None, None
        self.tool_banned = False

    def tcb_after(self, n):
        """[q4-tc-batch] After a step: once the thinking is closed (the model's own </think>, the step cut there; or a
        forced close, after its last token) the ban and cut go and the header's forced tokens go to the engine (qe_force);
        a header that still branches after them (several tools) or a refused force continues on the constrained path."""
        g, e, c = self.gen, self.gen.engine, self.tcb
        m = c.m
        if m.state == tool_choice.S_THINK:
            return
        if self.tcb_left is None:
            if self.tc is not None and self.tc.fz is not None:
                return  # the forced close of <think> is still in flight (its own qe_force)
            e.ban_tokens(self.slot, [])  # (the forced header holds <tool_call>, which the ban removes)
            e.cut_after(self.slot, -1)
            self.tool_banned = False
            ff = m.compute_ff_tokens()
            ff = ff[:max(0, self.max_new - self.n)]
            if ff and e.force(self.slot, ff):
                self.tcb_left = len(ff)
                return
            self.tcb_left = 0
        else:
            self.tcb_left = max(0, self.tcb_left - n)
            if self.tcb_left:
                return
        # the forced tokens are in and the header still open (a name branch): the constrained path from here
        self.tcb, self.tcb_left = None, None
        self.grammar = c
        if self.glk is None:
            self.glk = TokenLookup(list(self.ids) + list(self.det.ids), g.image_pad)
        c.fill(e.mask_buffer(self.slot)[0])
        e.constrain(self.slot, True)
        c.plan(e.spec_io(self.slot), e.mask_buffer(self.slot), g.args.mtp_k, self.glk)

    # [gl15-srv-guide] tool_choice of a format whose messages have headers (formats/glimmer_masks.py): the headers go through masks,
    # the bodies run on the normal path under a ban of a few tokens, and the engine ends a step at the token that closes a body.
    # self.grammar holds the constraint inside a header, self.guide inside a body.
    def guided(self):
        return (self.lp is None and getattr(self.gen, "tool_guide", False) and getattr(self.grammar.m, "state", None) in ("hdr", "body")
                and not (self.tc is not None and self.tc.active()))

    def guide_off(self):
        """Out of a body before its end (a forced close is about to write it): the constraint owns the slot again"""
        e, c = self.gen.engine, self.guide
        self.guide, self.tool_banned = None, False
        e.ban_tokens(self.slot, [])
        e.cut_after(self.slot, -1)
        self.grammar = c

    def guide_take(self, c, pending):
        """The step's tokens through the automaton: (tokens kept, the reply ends here)"""
        ok = []
        for i, t in enumerate(pending):
            if t in self.gen.eos:
                return ok + [t], False
            if not c.consume(t):
                print(f"tool_choice: the reply ends: {c.error}", flush=True)
                return ok, True
            ok.append(t)
            if c.done():
                return ok, True
            if c.released():  # (the call's header is complete: the rest of the step is free text)
                return ok + list(pending[i + 1:]), False
        return ok, False

    def guide_step(self, pending):
        """A step inside a header: the next masks, or a body without them, or done"""
        c, e = self.grammar, self.gen.engine
        pending, end = self.guide_take(c, pending)
        self.gsteps += 1
        if end or (pending and pending[-1] in self.gen.eos):
            return pending, end
        if c.released():
            self.release_grammar()
        elif c.m.idle() and e.cut_after(self.slot, c.m.ids.eom):
            e.constrain(self.slot, False)
            e.ban_tokens(self.slot, sorted(c.m.body_ban()))
            self.grammar, self.guide, self.tool_banned = None, c, True
        else:
            c.plan(e.spec_io(self.slot), e.mask_buffer(self.slot), self.gen.args.mtp_k, None)
        return pending, end

    def guide_feed(self, pending):
        """A step inside a body; behind its last token the next header is masked again"""
        c = self.guide
        pending, end = self.guide_take(c, pending)
        if not end and not c.m.idle():
            self.guide_off()
            self.constrain_by(c)
        return pending, end

    def constrain_by(self, c):
        """From the next step on the reply is constrained by c"""
        e = self.gen.engine
        self.grammar = c
        c.fill(e.mask_buffer(self.slot)[0])
        e.constrain(self.slot, True)
        c.plan(e.spec_io(self.slot), e.mask_buffer(self.slot), self.gen.args.mtp_k, None)

    def release_grammar(self):
        """Drop a tool_choice constraint whose forced part is done (Constraint.released): the slot decodes freely again;
        a logprobs reply stays constrained for its logits with every token allowed (as ThinkControl after its close)."""
        e = self.gen.engine
        self.grammar = None
        if self.lp is None:
            e.constrain(self.slot, False)
        elif not self.lpb_switch():  # [q4-logprobs-batch] (else: batched from here)
            e.mask_buffer(self.slot).fill(0xFFFFFFFF)
            e.constrain(self.slot, True)

    END_ROOM = 1024  # end_source: rows per reply beyond its tokens (drafts of two steps, the region rounded up)

    def end_source(self, t, alone):
        """[tc-truncated] Who wrote end token t: "model", "engine" (it ended a sequence that has no KV room left) or "either".
        The Qwen engines (27B, Flash-Next, Qwen4) end such a sequence with the config's <|endoftext|>, always as the only
        token of a step (q27 step_launch.inc, qfn capi_step.inc), when no room can be made (the others cannot be paused, or
        it does not fit even alone). The model ends its turns with <|im_end|> but can write <|endoftext|> too: for sure
        when the token is the reply's first or shares its step. Alone in a step it is taken for the engine's when the
        context is nearly full or the running replies and prompts together nearly fill the pool; else nobody can tell
        (pinned prefixes take room too). A complete structured output may end with any end token. The other engines do not
        end a reply this way (GLM does for a parked reply without context; the server ends it before)."""
        im_end = getattr(self.gen, "im_end", None)
        if not alone or formats.TOOL_FORMAT != "qwen" or im_end is None or t == im_end:
            return "model"
        c = self.grammar
        if c is not None and not isinstance(getattr(c, "m", None), tool_choice.ToolMatcher) and c.accepting():
            return "model"
        e = self.gen.engine
        if len(self.ids) + self.n + self.END_ROOM >= e.slots[self.slot]:
            return "engine"
        active, prefills = self.gen.jobs_ref
        held = sum(len(j.ids) + getattr(j, "n", 0) + self.END_ROOM for j in {id(j): j for j in (self, *active, *prefills)}.values())
        return "engine" if 0 < e.pool_now() <= held else "either"

    def model_ended(self):
        """The model ended the reply itself: not max_tokens, the context end, a stop string, the loop guard or a structured
        output / forced call cut short. And with <|im_end|>: the engines end a sequence that has no KV room left even alone
        with a made-up config end token (<|endoftext|>), which is a cut. Only a reply the model ended may have a broken
        closer repaired by the tool-call parser ([tc-close-cut])."""
        return bool(self.eos_end and not self.cut and self.finish == "stop" and self.end_tok is not None
                    and self.end_tok == getattr(self.gen, "turn_end", getattr(self.gen, "im_end", None)))

    def reply_cut(self):
        """[tc-truncated] Something else than the model ended the reply: max_tokens, the context or KV end, a stop string, the
        repetition guard, a generated <|im_start|>, a refused constraint. A call still open there is not a call
        (formats.tool_calls_or_text): its last value is whatever was written so far. Not when the stop string was the
        call's own end (stop_closed)."""
        return not self.stop_closed() if self.cut else not self.eos_end or self.end_open or self.finish != "stop"

    def stop_closed(self):
        """The reply was cut at a stop string that is the end of its tool call: the call is whole."""
        return bool(self.cut) and any(self.text_all.startswith(x, self.stop_sent)
                                      and formats.active().whole_at_stop(self.text_mk[:self.stop_sent], x) for x in self.stops)

    def call_in_block(self):
        """The model ended the reply itself with complete tool calls inside an open <think>: they are its calls. Not after a
        stop string, max_tokens, the context limit or the loop guard: such a cut can land right after a quoted call. The
        call's tokens are then not thinking tokens. Never under tool_choice none."""
        g = self.gen
        if (self.p.get("tool_choice") or {}).get("mode") == tool_choice.NONE:
            return False
        if not self.eos_end or self.end_open or self.cut or mark("<tool_call>") not in self.text_mk or not g.think_ids.ok:
            return False
        p = Parser(g.think_ids.open_at_end(self.ids, g.im_start))
        p.feed(self.text_mk)
        p.feed("", final=True, promote=True)
        if not p.promoted or not any(whole_tag(b) for b in call_blocks(p.tool_text)):  # (a call without this '>' stays reasoning: the tools are not known here)
            return False
        print("WARNING: the reply ended inside <think> with a complete tool call: running the call", flush=True)
        if self.tc is not None:
            tid, left, k = g.tok.token_to_id("<tool_call>"), p.tool_text.count(mark("<tool_call>")), len(self.det.ids)
            while left and k > 0:
                k -= 1
                left -= self.det.ids[k] == tid
            self.tc.n -= min(self.tc.n, len(self.det.ids) - k)
        return True

    def answer_call(self):
        """The reply's answer (marked text: after the real </think>, before the first real tool call) and whether the reply
        made a tool call (formats/<format>.py answer_call). Qwen / GLM: a real <tool_call> token, not the text (review L3).
        DSV4 ([dsv4-rel8-dsml]): the calls are plain text, so the reply's own parser decides (a DSML block in the answer,
        not one quoted in the reasoning), as the HTTP side does. Inkling: the content messages; a call = a parsed invoke
        body."""
        return formats.active().answer_call(self)

    def stop_from(self):
        """Where client stop sequences may match in text_all, None: not yet. On a guard-opened thinking turn they start at
        the answer's first character: the client asked for no reasoning, and its stops (ReAct "Observation:", "\\n\\n") must
        not end the reply mid-thought or in the blank line after </think>. The real </think> (marked): a block can reopen,
        and the same string in the text is text. tool_choice required / named (tool_hold): not before the forced call is
        complete (thinking, header and arguments: a stop such as "\n" or "\n\n" would cut its arguments, and the client
        would run a call with truncated values), then from the end of its real </tool_call> on."""
        if self.tool_hold:
            i = self.text_mk.find(mark("<tool_call>")) if self.grammar is None and self.tcb is None else -1  # (the first real one: forced)
            j = self.text_mk.find(mark("</tool_call>"), i) if i >= 0 else -1
            if j < 0:
                return None
            self.tool_hold = False
            self.answer_at = j + len("</tool_call>")
        if self.answer_at is None and getattr(getattr(self.gen, "profile", None), "is_inkling", False):
            from formats import inkling
            self.answer_at = inkling.answer_start(self.text_mk)   # [ink-srv-capi] the body of the latest content message
            return self.answer_at
        if self.answer_at is None and getattr(getattr(self.gen, "profile", None), "is_gptoss", False):
            i = self.text_mk.rfind(mark("<|channel|>") + "final")  # [srv-gptoss] the answer = the final message's body
            j = self.text_mk.find(mark("<|message|>"), i) if i >= 0 else -1
            if j >= 0:
                self.answer_at = j + len("<|message|>")
            return self.answer_at
        if self.answer_at is None and formats.active().stop_spans is not None:
            spans, _ = formats.active().stop_spans(self.text_mk)
            self.answer_at = spans[0][0] if spans else None
            return self.answer_at
        if self.answer_at is None and not self.tc.open:
            tag = mark("</think>")
            i = self.text_mk.rfind(tag)
            rest = self.text_all[i + len(tag):]
            if i >= 0 and rest.strip():
                self.answer_at = len(self.text_all) - len(rest.lstrip())
        return self.answer_at

    def stop_scan(self, s, ending):
        """A request with stop sequences: takes new text, returns what may go to the client now and where the reply is cut
        (-1: not cut). Text that could still become a stop waits, so what the client gets does not depend on where steps
        end. The cut is the leftmost stop of the reply: a stop found while an earlier-starting one can still complete waits
        too. `ending`: nothing more comes, the waiting text goes out."""
        self.text_all += unmark(s)  # the text itself (stops); on_text gets the marked text
        self.text_mk += s
        t, sent = self.text_all, self.stop_sent
        a = self.stop_from()
        if a is None:  # nothing to scan yet: all of it goes out (the parser holds its own tags)
            self.stop_sent = len(t)
            return self.text_mk[sent:], -1
        spans, hold, tail = [(a, len(t))], len(t), True
        if formats.TOOL_FORMAT == "dsml":
            spans, hold, tail = self.dsml_spans(t, a, ending)
        elif getattr(getattr(self.gen, "profile", None), "is_inkling", False):
            from formats import inkling  # [ink-srv-review-fix] L5: content bodies only (no later reasoning, no tool-call JSON)
            spans, tail = inkling.stop_spans(self.text_mk)
            spans = [(u, v) for u, v in spans if v > a] or [(a, a)]
        elif formats.active().stop_spans is not None:
            spans, tail = formats.active().stop_spans(self.text_mk)
            spans = [(u, v) for u, v in spans if v > a] or [(a, a)]
        a = max(sent, a)  # (the text in front of the answer goes out with what follows)
        found = [p for u, v in spans for p in (t.find(x, max(u, a), v) for x in self.stops) if p >= 0]
        pos = min(found) if found else -1
        # hold: start of the longest end of the text that begins a stop (inside a DSML block nothing can begin one)
        h0 = hold
        for x in self.stops if tail else ():
            for n in range(min(len(x) - 1, h0 - max(a, spans[-1][0])), 0, -1):
                if x.startswith(t[h0 - n:h0]):
                    hold = min(hold, h0 - n)
                    break
        if pos >= 0 and (ending or hold >= pos):
            self.stop_sent = pos
            return self.text_mk[sent:pos], pos
        end = len(t) if ending else hold
        self.stop_sent = end
        return self.text_mk[sent:end], -1

    def dsml_spans(self, t, a, ending=False):
        """[dsv4-rel8-think] DSV4 (shared_server_review L7): client stops never match inside a DSML call block (the
        blank line before it counts as its start; dsv4_app scanned the content only), as tool_hold waits for the forced
        call's end. Returns the (start, end) spans of t from a on where a stop may match, the end of the text a stop
        may still begin in (an end of the text that can still become a block start waits), and whether that end is
        free text (False: inside an open block)."""
        lead, call, end = DsmlParser.LEAD, DsmlParser.CALL, DsmlParser.END_CALL
        spans, u = [], a
        while True:
            k = t.find(call, u)
            if k < 0:
                break
            b = k
            while b > u and k - b < len(lead) and t[b - 1] == "\n":
                b -= 1
            spans.append((u, b))
            e = t.find(end, k)
            if e < 0:
                return spans, len(t), False
            u = e + len(end)
        head = lead + call
        n = 0 if ending else next((n for n in range(min(len(head) - 1, len(t) - u), 0, -1)
                                   if head.startswith(t[-n:]) or call.startswith(t[-n:])), 0)
        spans.append((u, len(t) - n))
        return spans, len(t) - n, True

    def kept_tokens(self, text):
        """Reply tokens wholly inside the text before the stop (trailing whitespace dropped: the
        reply comes back stripped)."""
        dec, ids = self.gen.tok.decode, self.det.ids
        t = text.rstrip()
        k = len(ids)
        while k > 0 and not t.startswith(dec(ids[:k], skip_special_tokens=False)):
            k -= 1
        return k

    def stop_risk(self):
        """A stop sequence may start at the step in flight's pending token or in its drafts and end
        past them: the step must stay undoable (no step queued after it)."""
        if STOP_ROLLBACK == 1:
            return True
        dec = self.gen.tok.decode
        tail = self.det.ids[-4:]
        d = self.gen.engine.drafts(self.slot)
        t0 = len(dec(tail[:-1], skip_special_tokens=False))
        for j in range(len(d) + 1):
            u = dec(tail + d[:j], skip_special_tokens=False)[t0:]
            for x in self.stops:
                for q in range(len(u)):
                    w = u[q:]
                    if w.startswith(x) or x.startswith(w):
                        return True
        return False

    def parkable(self):
        """[q27-park-c] A reply the engine can park and resume bit-identically: no grammar / logprobs / token ban / images,
        not finished (the engine refuses steering, LSA and the rest itself)."""
        return (not self.finished and self.grammar is None and self.lp is None and not self.tool_banned and
                self.tcb is None and self.guide is None and
                # [logit-bias] (qe_logit_bias is kept over park / unpark, the ban of bias_mode "ban" is not)
                (self.bias is None or self.gen.engine.bias_mode == "full") and
                not getattr(self.ids, "mm", None) and not (getattr(self, "tc", None) is not None and self.tc.active()))  # (forced close in flight)

    def cache_lost(self):
        """A long prompt that came back mostly uncached: a restore that found only an early checkpoint, or the main thread's
        context lost from the archive. Only when the cache ended before the end of the conversation's last request: a long
        new message behind a history that is cached to its last token is no loss."""
        n, end = len(self.ids), getattr(getattr(getattr(self.ids, "agent", None), "conv", None), "end", None)
        return (n >= 16384 and 2 * self.reused < n and (self.src == "archive" or self.prio >= 2) and
                end is not None and self.reused < min(end, n) - 2)

    def check_done(self):
        """Release the slot and wake the caller once finished (or cancelled)."""
        if not self.finished and (self.cancelled() or self.gen.stopping):
            self.shut = self.gen.stopping and not self.cancelled()  # shutdown: run() raises (error event)
            self.finished = True
            if self.cancelled() and getattr(self.cancelled, "why", "client") == "client":
                self.client_gone = True
        if not self.finished:
            return False
        if not self.done.is_set():
            promoted = self.call_in_block()
            ans, call = self.answer_call()
            if self.prio == 1 and self.finish == "stop" and not call:
                self.gen.engine.set_prio(self.slot, 0)  # a subagent that is done (no tool to run)
            if getattr(self, "det", None) is not None:  # its final reply is recognised in a parent's history
                self.gen.agents.finished(getattr(self.ids, "agent", None), unmark(ans), call, split=False)
            ds = engine_stats.delta(getattr(self, "ds0", None), self.gen.dstats.read(self.slot))
            trimmed = None
            if getattr(self, "keep", None) is not None:
                trimmed = self.gen.engine.trim(self.slot, len(self.ids) + self.keep)
                if trimmed:  # (hotfix_1331 review F4: Flash-Next's qe_trim binds this slot: the next single step resumes its own)
                    self.gen.cur_slot = -1
            t2 = time.time()
            self.stats = {"prompt_tokens": len(self.ids), "cached_tokens": self.reused,
                          "cache_src": self.src,
                          "completion_tokens": self.n_out(), "finish": self.finish,
                          "ended": self.model_ended() or self.stop_closed(),
                          "cut": self.reply_cut() and ("stop" if self.cut else True),
                          "slot": self.slot,
                          "prefill_s": self.t1 - self.t0, "decode_s": t2 - self.t1,
                          "queue_s": max(0.0, self.t0 - self.t_enq)}
            if self.lp is not None:
                self.stats["logprobs"] = self.lp_out  # (entries no text carried: the HTTP side's last chunk)
            if ds is not None:
                self.stats["drafts"] = ds  # [steps, MTP drafted, accepted, lookup drafted, accepted]
            if trimmed is not None:
                self.stats["stop_trim"] = trimmed
            if getattr(self, "client_gone", False):
                self.stats["cancelled"] = True  # (complete(): no empty-reply retry for a client that left)
            if promoted:
                self.stats["promote_call"] = True
            if self.penalty:
                self.stats["penalty"] = self.penalty
            if self.guarded:
                self.stats["loop_guard"] = self.guarded
            tc = getattr(self, "tc", None)
            if tc is not None:
                self.stats["think"] = tc.stats()
                g = self.gen
                g.think_add("requests_with_budget", tc.budget is not None)
                g.think_src(tc.src)
                if tc.forced:
                    g.think_add("forced_" + tc.forced)
                if tc.failed:
                    g.think_add("forced_failed")
            if getattr(self, "det", None) is not None and not self.cancelled() and not getattr(self, "shut", False):
                er = empty_reply(self)  # a turn with no text and no tool call: say why (EOS after think / cut-off)
                if er is not None:
                    g = self.gen
                    g.think_add("empty_replies")
                    g.think_add("empty_" + self.finish)
                    g.think_add("empty_after_forced_close", bool(er["forced"]))
                    self.stats["empty"] = {k: v for k, v in er.items() if k != "line"}
                    print(er["line"], flush=True)
            if self.p.get("tool_choice"):
                self.stats["tool_choice"] = self.p["tool_choice"]["mode"] + (" (cut)" if self.p["tool_choice"].get("cut")
                                                                             else " (ban)" if self.tool_banned else "")
            if self.bias is not None:
                self.stats["logit_bias"] = len(self.bias)
            if self.grammar is not None:
                self.stats["grammar_s"] = self.grammar_s
                self.stats["grammar_steps"] = self.gsteps
                self.stats["grammar_forced"] = self.grammar.n_forced
            self.gen.metrics.finished(self)
            if STEP_PROF and self.prof:
                prof_write(self)
            # [q27-end-drain] the reply is done before the release: release() waits for the speculative step queued
            # ahead (one step, ~21 ms on one 27B card), which the client should not wait for. The slot is still released
            # right here, on this (the generator's) thread, before it takes the next request: the order of slot reuse
            # is unchanged. remember / remember_turn feed encode() of the NEXT request, which runs on the HTTP thread
            # as soon as the client has the reply, so they run before done (review q27_1card3 M1: a fast agent turn
            # inside the release window would otherwise re-tokenize the reply text and miss the prefix cache)
            keep_out = None
            if getattr(self, "det", None) and (not self.cut or getattr(self, "keep", None) is not None):
                keep_out = self.det.ids if not self.cut else self.det.ids[:self.keep]
                self.gen.remember_turn(self.ids, keep_out, self.text_mk if self.reply_cut() else None)
                conv = getattr(getattr(self.ids, "agent", None), "conv", None)
                if conv is not None:
                    conv.end = len(self.ids) + len(keep_out)
                if getattr(self.ids, "mm", None):  # (images: only what the next turn needs)
                    keep_out = None
                elif not promoted:  # (the next turn renders a </think> the tokens don't have: not a changed reply)
                    self.gen.remember(self.affinity, self.ids, keep_out)
            self.done.set()
            self.gen.engine.release(self.slot)
            if getattr(self, "client_gone", False):
                self.gen.cancel_note(self, f"it generated ({getattr(self, 'n', 0)} tokens out)")
            if keep_out is not None:
                self.gen.engine.add_corpus(keep_out)
            if tc is not None and getattr(self.ids, "mm", None) is not None:
                tc.job = None  # [gl15-srv-img] job and control hold each other: the images would stay until the garbage collector comes by
        return True

    def fail(self, ex):
        if self.slot >= 0:
            try:
                self.gen.engine.release(self.slot)
            except Exception:
                pass
        info = getattr(self.ids, "agent", None)
        if info is not None and getattr(self, "det", None) is None:  # (what its client sent did not change the cache)
            info.ran, info.tools = False, None
        self.error = ex
        self.finished = True
        self.gen.metrics.finished(self, None if isinstance(ex, Cancelled) else ex)  # (a client that left: no error)
        self.done.set()


class Cancelled(SequenceFault):
    """[srv-disconnect] the request ended because its client left (queued, prefilling, parked): no engine error (not
    counted as one; the reply, written to nobody, is a 499)"""
