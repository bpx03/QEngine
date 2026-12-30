"""Admission (which queued request starts next), the queue-aware prefill / decode split and the
scheduler defaults (--prefill-share-min, --park-reserve, --pause-wait, ...)."""
import array
import collections
import ctypes
import math
import sys
import time

from engine import SequenceFault
from features.steering import DEFAULT as STEER_DEFAULT
from features.vision_input import IMG_TOKEN
from qe_env import env_int


class Ids(list):
    """Prompt token ids plus the end of the system part (see Generator.encode) and, for prompts
    with images, mm = (image embeddings, M-RoPE positions, position shift) for the engine."""
    hint = 0
    mm = None
    label = ""
    img = (0, 0)
    agent = None  # agents.Info: main-thread detection of the request (prio, tracker feedback)
    at = None  # hash of the prompt's text tokens (without the images' rows): under it the next turn looks up the reply (Generator.replies)
    own = ()  # the same for the replies of the history that went in with the model's own tokens
    _c = None

    def c_ints(self):
        """The ids as a C int array, made once and kept with the prompt (400K tokens: 22 ms each time from the list; the
        queue asks for every waiting prompt twice a second, issue #175). Made again when the length changed."""
        if self._c is None or len(self._c) != len(self):
            self.keep(array.array("i", self))
        return self._c

    def keep(self, arr):
        """arr: the same ids as an array('i'), e.g. put together from cached segments: from the list it costs 6-10 ms per 200K."""
        self._c = (ctypes.c_int * len(arr)).from_buffer(arr)


def id_array(ids):
    """A new array('i') of token ids; from an Ids a plain memory copy."""
    if not hasattr(ids, "c_ints"):
        return array.array("i", ids)
    a = array.array("i")
    a.frombytes(bytes(ids.c_ints()))
    return a


def image_rows(ids, at):
    """How many of the ids from `at` on are image rows"""
    return sum(map(IMG_TOKEN.__le__, ids[at:]))


class ReadRate:
    """Reading speed for the monitors: prompt tokens computed per second of prompt passes, over the last SPAN seconds of them.
    Time without a pass (decode steps, an idle server) does not count, so the number stands still when nothing is read. Passes
    of a few tokens do not count either: they take about as long as a few hundred, which is latency and not reading speed."""
    SPAN = 10.0
    MIN_TOK = 512

    def __init__(self):
        self.q, self.tok, self.s, self.open = collections.deque(), 0, 0.0, 0.0
        self.t0, self.all_tok, self.all_s = None, 0, 0.0  # all passes since the statistics began

    def add(self, tok, s):
        self.open += s
        if tok <= 0:  # an engine that moves the rows only at the prompt's end: this pass's time waits for them
            return
        d, self.open = self.open, 0.0
        self.all_tok += tok
        self.all_s += d
        if tok < self.MIN_TOK:
            return
        self.q.append((tok, d))
        self.tok += tok
        self.s += d
        while self.s - self.q[0][1] >= self.SPAN:
            t, d = self.q.popleft()
            self.tok -= t
            self.s -= d

    def given_up(self):
        """A prompt ended without its rows (client gone, a fault): the time of its passes is not the next prompt's"""
        self.open = 0.0

    def value(self):
        return self.tok / self.s if self.s > 0 else 0.0

    def stats(self, t0):
        """For /api/stats; t0: when the session's statistics began (a reset starts the totals over)"""
        if t0 != self.t0:
            if self.t0 is not None:
                self.all_tok, self.all_s = 0, 0.0
            self.t0 = t0
        return {"read_tok_s": round(self.value()), "read_win": self.tok, "read_tokens": self.all_tok, "read_s": round(self.all_s, 3)}


class QaSplit:
    """Queue-aware prefill / decode time split (Admission.qa step A). Prefill and decode time over the
    last ~QA_TAU seconds (exponential decay); window() = the decode time after a prefill pass of tc seconds."""

    def __init__(self, smin, smax, short_s=0.0):
        self.smin, self.smax, self.short_s = smin, smax, short_s
        self.acc = [0.0, 0.0]  # decayed seconds of prefill passes / decode steps
        self.t = time.time()

    def add(self, k, dt):
        now = time.time()
        f = math.exp(-(now - self.t) / QA_TAU)
        self.acc = [self.acc[0] * f, self.acc[1] * f]
        self.acc[k] += dt
        self.t = now

    def window(self, tc, adm, inflight, queue, active):
        """Prompts in flight / queued: the next pass serves the one with the least left (shortest first). Short (at most
        --prefill-short rows): no decode window beyond the one step the loop runs anyway; else the decoders' share by head
        count A / (A + W) within [smin, smax]. Either way the decoders' share over the window stays >= smin."""
        e = adm.e
        if self.short_s > 0 and any(j.est is None for j in queue):
            # (shared batches: a request that arrived during the pass has no estimate yet; counted as its whole prompt it
            # made a short turn look long, and the decoders got a head-count window while it waited: 16 in flight TTFT
            # p50 0.61 s vs 0.35 s for the fixed split)
            adm.estimate(time.time())
        lefts = [len(j.ids) - max(0, e.prefill_pos(j.slot)) for j in inflight]
        lefts += [j.est if j.est is not None else len(j.ids) for j in queue]
        A = sum(1 for j in active if not j.finished)
        W = len(inflight) + len(queue)
        s = 0.0
        if lefts and min(lefts) > adm.short and A > 0:
            s = min(self.smax, max(self.smin, A / (A + W)))
        elif self.short_s > 0 and A > 0:
            # shared prefill batches, a short prompt next: a fixed short window after every pass and no catch-up window
            # (arrivals during it join the next shared batch; the catch-up of the floor came in bursts that held the
            # queued prompts: 16 in flight TTFT mean 0.78-0.90 s vs 0.43 s with the fixed 0.10 split)
            return tc * self.short_s / (1 - self.short_s)
        win = tc * s / (1 - s) if 0 < s < 1 else 0.0
        pf, dec = self.acc
        if self.smin > 0 and pf + dec > 0:  # floor: the decoders' share of the recent time
            win = max(win, (self.smin * (pf + dec) - dec) / (1 - self.smin))
        return win


def seats_of(engine, args):
    """Conversations served at once: the engine's slots, or fewer where QE_MAX_SEQS asks for fewer and the engine chose its
    slots itself ([common-names] model_profile.common_seats)."""
    n, wish = len(getattr(engine, "slots", []) or []), getattr(args, "seats_wish", None)
    return min(n, wish[0]) if wish else n


class Admission:
    """Which queued request the scheduler starts next (engine thread; called under gen.cv)."""

    def __init__(self, gen):
        self.g, self.e, a = gen, gen.engine, gen.args
        self.aging, self.pre_min = a.prefill_aging, a.preempt_min
        self.backfill_wait = getattr(a, "backfill_wait", 0)
        # a request pauses others only after waiting this long (a short turn does not pay two full KV transfers of a
        # sequence that would end in seconds; review M1)
        self.pause_wait = getattr(a, "pause_wait", PAUSE_WAIT)
        self.k = a.mtp_k
        self.last_note = 0.0
        # several prompts in one prefill batch (Flash-Next): every admitted text prompt joins the next batches
        self.multi = gen.engine.can_prefill_multi() if hasattr(gen.engine, "can_prefill_multi") else False
        # passes bound by the PCIe copies of the host-backed experts (2 cards): the large batch also while requests wait
        self.pass_bound = self.multi and gen.engine.prefill_pass_bound()
        # shared batches: cut-ins at any time, the longest prompt in flight keeps this share of the rows (0: the old
        # cut-in rounds with the preempt_min gap). Default (None): 0.5 where passes are copy-bound (measured there,
        #), else 0; an explicit value applies on any Flash-Next server
        # (then the model profile's long_share, if it has one)
        prof_d = getattr(getattr(gen, "profile", None), "defaults", None) or {}
        ls = getattr(a, "long_share", None)
        if ls is None:
            ls = prof_d.get("long_share", LONG_SHARE if self.pass_bound else 0.0)
        elif not 0.0 <= ls <= 0.95:
            print(f"[sched] --long-share {ls} out of [0, 0.95]: {min(0.95, max(0.0, ls))} used", flush=True)
        self.long_share = min(0.95, max(0.0, ls)) if self.multi else 0.0
        self.long_job, self.credit, self.pos0 = None, 0.0, None
        # --fill-passes 1 (opt-in, with a share): the other prompts in flight take each shared batch first, oldest
        # first; the longest prompt fills the rest of every pass and keeps at least long_share of its rows (it leads
        # capped to that share when the others want more). Default 0: the per-pass credit rule; full
        # passes did not beat it on short appends in the user profile
        # (not in mode B, FLASH_PAR=pp: its stage queues take whole prompts and ignore row caps)
        self.fill = bool(getattr(a, "fill_passes", 0)) and (getattr(gen.engine, "par", None) or {}).get("mode", "tp") != "pp"
        self.caps = {}
        # queue-aware split (--prefill-share-min < --prefill-share; engines that prefill one prompt per pass, time split):
        # short prompts never wait for a decode window, a long one shares the time by head count, the decoders keep a
        # floor share over the last QA_TAU seconds; cut-ins up to --prefill-short rows (step A).
        # Default on for the 27B and Flash-Next in TP mode with passes not bound by expert copies (3 cards; measured
        # there; Flash-Next: the time split only, a fixed 0.10 window after every pass while short prompts are next, its
        # shared batches keep their own cut-in rules); an explicit --prefill-share-min applies to any such engine
        smin = getattr(a, "prefill_share_min", None)
        fam = getattr(getattr(gen, "profile", None), "family", None)
        # [img-cutin] a request whose images are all in the caches cuts in like text: only where the profile has the key (every family
        # with images), its value: the default. Flash-Next and Qwen4 compute such a prompt in a pass of its own when batch_order puts it
        # first (reads_alone)
        ci, own = getattr(a, "cutin_images", None), prof_d.get("cutin_images")
        self.cutin_images = own is not None and bool(own if ci is None else ci)
        self.alone_fam = self.multi and fam == "qwen38-flash-next"
        # --cutin-images 2 (opt-in): a request with new images cuts in too, where such a prompt has a pass of its own. Its rows have their
        # own place in the engine's image table (qe_img::first_gap), its positions are set before each of its passes
        self.cutin_new = self.alone_fam and self.cutin_images and ci == 2
        self.new_rows = 0  # new image rows in flight beside the prompt with the most of them (pick_next)
        if self.cutin_new:
            print(f"[sched] --cutin-images 2: requests with new images cut in on long prompts, up to {CUTIN_ROWS} image rows beside the largest prompt",
                  flush=True)
        elif ci == 2 and self.cutin_images:
            print("[sched] --cutin-images 2 is for Flash-Next and Qwen4 with shared prefill batches: used as 1", flush=True)
        smax = getattr(a, "prefill_share", 0.5)
        if smin is None:
            smin = prof_d.get("prefill_share_min")
        if smin is None:
            # (Flash-Next with passes bound by host-backed expert copies (2 cards) or in mode B: not measured, the fixed split)
            smin = (QA_SHARE_MIN if fam == "qwen38-27b" else
                    QA_SHARE_MIN_MULTI if fam == "qwen38-flash-next" and not self.pass_bound and
                    (getattr(gen.engine, "par", None) or {}).get("mode", "tp") == "tp" else smax)
        self.share_min = min(max(0.0, smin), smax)
        self.short = max(1, int(getattr(a, "prefill_short", 4096)))
        self.qa = (self.share_min < smax and getattr(a, "prefill_chunk", 0) > 0 and
                   getattr(a, "prefill_turns", "time") not in ("slices", "rounds"))
        # (the cut-in rule between the chunks of a long prompt: engines that prefill one prompt per pass only)
        self.qa_cut = self.qa and not self.multi
        if self.qa:
            short_txt = (f"prompts up to {self.short} rows next: the decoders get {self.share_min:.2f} of the time after every "
                         f"pass" if self.multi else
                         f"prompts up to {self.short} rows run back to back with one decode step between passes")
            print(f"[sched] queue-aware prefill split: {short_txt}; longer ones leave the decoders A / (A + W) of the time within "
                  f"[{self.share_min:.2f}, {smax:.2f}]; decoders' floor {self.share_min:.2f} over {QA_TAU:.0f} s",
                  flush=True)
        # [q27-park-c] park replies beyond the seats: default on for the 27B (measured there), any engine with qe_park when
        # --park 1 is given
        pk = getattr(a, "park", None)
        if pk is None:
            # ([qfn-ttft-park] Flash-Next: measured on 3 cards in TP mode with shared batches; 2 cards (passes bound by
            # expert copies) and mode B keep it off)
            pk = 1 if fam == "qwen38-27b" or (fam == "qwen38-flash-next" and self.multi and not self.pass_bound and
                                              (getattr(gen.engine, "par", None) or {}).get("mode", "tp") == "tp") else 0
        self.seats, slots = seats_of(self.e, a), len(getattr(self.e, "slots", []) or [])
        self.cap = self.seats if self.seats < slots else None  # (None: the engine's own slot count limits)
        wish = getattr(a, "seats_wish", None)
        if wish and wish[1] > slots:
            print(f"[settings] warning: QE_MAX_SEQS: wanted {wish[1]}, used {slots}" +
                  (f", the automatic choice ({wish[3]}); {wish[2]} sets it exactly" if wish[3] else ", what the engine made"),
                  flush=True)
        elif wish and wish[3]:
            print(f"[settings] QE_MAX_SEQS={wish[0]}: at most {wish[0]} conversations at once (the model made {slots} slots)", flush=True)
        rv = getattr(a, "park_reserve", None)
        if rv is None:  # (Flash-Next: the reserved seats' prompts share prefill batches; 4 measured over 2)
            rv = PARK_RESERVE_MULTI if self.multi else PARK_RESERVE
        self.reserve = max(1, int(rv))
        self.park = bool(pk) and hasattr(self.e, "can_park") and self.e.can_park() and self.seats > self.reserve + 1
        if self.park:
            print(f"[sched] replies beyond {self.seats - self.reserve} decoding sequences are parked in host memory after "
                  f"their first token ({self.reserve} seats kept for prompts) and resume oldest first", flush=True)
        # --preempt-max default: the profile's (Flash-Next 8192) with the shared-batch cut-ins, else the old 1024
        if getattr(a, "preempt_max", None) is None:
            d = getattr(getattr(gen, "profile", None), "defaults", None) or {}
            a.preempt_max = d.get("preempt_max", 1024) if self.long_share > 0 else 1024
        self.pre_max = a.preempt_max
        # pass-bound (a pass costs ~0.65 s of PCIe expert copies whatever its rows): the big batch also while others decode,
        # ~2x the prompt rows per decode stall of +0.13 s (agents + long prompts: short-turn TTFT p90 -41..-58 %,
        #), at most the measured 4096; an explicit --prefill-chunk keeps its value
        busy = min(getattr(a, "prefill_chunk_idle", 0), PASS_BOUND_CHUNK)
        if self.pass_bound and getattr(a, "prefill_chunk_auto", False) and busy > a.prefill_chunk > 0:
            a.prefill_chunk = busy
            print(f"[sched] prefill chunk {a.prefill_chunk} also while sequences decode (passes bound by expert copies)",
                  flush=True)
        if self.long_share > 0:
            print(f"[sched] cut-ins up to {self.pre_max} tokens join the shared prefill batches at once; the longest prompt "
                  f"keeps {self.long_share:.2f} of the rows", flush=True)
        if self.multi:
            print(f"[sched] several queued prompts share prefill batches"
                  f"{' (passes bound by host-backed expert copies: large batches also while requests wait)' if self.pass_bound else ''}",
                  flush=True)

    def note(self, msg):  # scheduler notes that would repeat every loop: at most one per second
        if time.time() - self.last_note > 1.0:
            self.last_note = time.time()
            print(msg, flush=True)

    def estimate(self, now):
        # prefill cost of the queued requests: prompt tokens minus what the caches hold
        # (engine probe, no side effects; refreshed at most twice a second)
        # A request that the engine refuses here ends with that error: this runs outside of any `try` of the scheduler loop,
        # whose thread would end with it, and with the thread every other request (review of [m5-steer2], M1)
        e = self.e
        for j in list(self.g.queue):
            if j.est is None or now - j.t_est > 0.5:
                try:
                    e.set_steering(*j.p.get("steering_sel", STEER_DEFAULT))  # (cached states are keyed by it)
                    j.est = len(j.ids) - e.probe_cached(j.ids)
                    j.t_est = now
                except Exception as ex:
                    self.g.queue.remove(j)
                    print(f"[sched] ERROR, the request ends, the server goes on: {type(ex).__name__}: {ex}", flush=True)
                    j.fail(ex if isinstance(ex, SequenceFault) else SequenceFault(f"the engine refused the request: {ex}"))

    def turn_waits(self, now):
        """True: a queued request is the next turn of a conversation the caches hold (at least half of 4,096 tokens or more).
        It starts at once: the wait for a burst (--burst-wait) is for several new prompts, and it was 5 ms of every turn."""
        self.estimate(now)
        # (cached behind its system part: several new subagents with one large system part are a burst)
        return any(len(j.ids) >= 4096 and 2 * j.est <= len(j.ids) and len(j.ids) - j.est > (getattr(j.ids, "hint", 0) or 0) + 64 for j in self.g.queue)

    def img_waits(self, j):
        """A request with images starts only when no other prompt is being read. With --cutin-images 1 that holds only while image
        rows are among the tokens the caches do not hold (asked after the size: it goes over these tokens). The estimate may be 0.5 s old:
        when the cached part is gone at the start, the engine reads the images with the prompt, Glimmer has them brought again (ImagesDue).
        With --cutin-images 2 new image rows wait only while they do not fit beside the others in flight (CUTIN_ROWS)"""
        mm = getattr(j.ids, "mm", None)
        if not mm or not self.cutin_images:
            return bool(mm)
        seen = getattr(j, "img_new", None)  # (est, rows): the queue is asked at every step of the loop, the answer changes with the estimate alone
        if seen is None or seen[0] != j.est:
            seen = j.img_new = (j.est, image_rows(j.ids, len(j.ids) - j.est))
        return seen[1] > 0 and not (self.cutin_new and self.new_rows + seen[1] <= CUTIN_ROWS)

    def rows_beside(self, prefills):
        """The image rows that the prompts in flight have in the engine's table (those behind the place where each start went on), without
        the prompt with the most of them: the table has to hold that one in any case"""
        for j in prefills:
            if getattr(j, "img_fly", None) is None:
                j.img_fly = image_rows(j.ids, getattr(j, "pf0", 0)) if getattr(j.ids, "mm", None) else 0
        rows = [j.img_fly for j in prefills]
        return sum(rows) - max(rows, default=0)

    def reads_alone(self, j):
        """Flash-Next, Qwen4: this prompt has no place in a shared batch (images, a mask from its first token on: qe_prefill_multi). When it is
        first in batch_order it has the whole pass, whatever its row cap"""
        return self.alone_fam and any(getattr(x, k, None) is not None for x, k in ((j.ids, "mm"), (j, "grammar"), (j, "lp")))

    def cut_tokens(self, j):
        """What a cut-in counts in the round of the long prompt (round_tok). A round is one batch of tokens because cut-ins share passes; a turn
        behind an old image has a pass of its own there, so it counts an eighth of the round at least (30 tokens each made a round of 150 passes)"""
        return max(j.est, self.join_cap() // MULTI_MAX) if self.alone_fam and getattr(j.ids, "mm", None) else j.est

    def pick_next(self, now, prefills):
        """The queued requests that may be prefilled next, best first (empty: keep waiting): the
        least left to compute, aged so that nothing starves (every second of waiting is worth
        `aging` tokens); every conversation alike (no main-thread rule, user decision 2026-11-12).
        While a long prompt is in progress only a request with at most preempt_max tokens left may
        cut in (this cut-in rule only with --long-share 0; with a share the shared-batch rule below
        applies)."""
        q = self.g.queue
        if not q:
            return []
        self.estimate(now)
        if not q:  # (the only one was refused)
            return []
        order = sorted(range(len(q)), key=lambda i: q[i].est - (now - q[i].t_enq) * self.aging)
        if not prefills:
            return order
        if self.cutin_new:
            self.new_rows = self.rows_beside(prefills)
        join = []
        if self.multi and len(prefills) < MULTI_MAX and self.long_share <= 0:
            # text prompts join the shared batches of the ones in flight while all of them fit one batch (a long prompt
            # gains nothing from sharing and admitting it early only claims its KV region ahead); else the cut-in rule
            cap = self.join_cap()
            left = sum(len(j.ids) - max(0, self.e.prefill_pos(j.slot)) for j in prefills)
            if self.cutin_images and left <= cap and now - q[order[0]].t_enq > self.backfill_wait and self.img_waits(q[order[0]]):
                return []  # nothing starves: a new image has waited long enough, the batch drains and it starts next
            join = [i for i in order if left + q[i].est <= cap and not self.img_waits(q[i])]
            if join:
                return join
        left_of = lambda j: len(j.ids) - max(0, self.e.prefill_pos(j.slot))
        long_ = max(prefills, key=left_of)
        pos = max(0, self.e.prefill_pos(long_.slot))
        if self.long_share > 0:
            # (this includes the join rule above: a prompt that fits one batch with the ones in flight also joins)
            # shared batches with a guaranteed share for the longest prompt (batch_order): a text prompt with at most
            # preempt_max tokens left joins the next batch at once, whatever the long one has done since the last
            # cut-in. Before, it waited for preempt_min tokens of the long prompt between rounds, and a 1-8K tool result
            # (above preempt_max 1024) waited for the whole long prompt
            if len(prefills) >= MULTI_MAX:
                return []
            cap = self.join_cap()
            left = sum(left_of(j) for j in prefills)
            # (by size and age only, no main-thread rule: user decision 2026-11-12, every conversation alike)
            elig = lambda i: (q[i].est <= self.pre_max or left + q[i].est <= cap) and not self.img_waits(q[i])
            # nothing starves: once the best queued request by the aged order cannot join (too large, images) and has
            # waited backfill_wait, nothing more joins, the prompts in flight drain and it starts next (before: shorts
            # arriving every few seconds kept the batch busy and a 20K prompt or an image turn waited without bound)
            if not elig(order[0]) and now - q[order[0]].t_enq > self.backfill_wait:
                return []
            return [i for i in order if elig(i)]
        if self.pre_max <= 0 or (len(prefills) >= 2 and not self.multi):
            return []
        if self.qa_cut:
            # queue-aware split: a queued text request with at most --prefill-short rows (and fewer than the prompt in
            # flight has left) starts between its chunks, whatever it has left; the long prompt gets at least one pass
            # between two cut-ins (cut_at: its position at the last one): at least a third of the passes with 4K cut-ins (two
            # passes each), half with cut-ins of one pass
            left_long = len(long_.ids) - pos
            if long_.cut_at is not None and pos <= long_.cut_at:
                return []
            return [i for i in order if q[i].est <= self.short and q[i].est < left_long and not self.img_waits(q[i])]
        if len(long_.ids) - pos < self.pre_min:
            return []
        cuts = [j for j in prefills if j is not long_]
        if cuts:
            # a cut-in round (shared batches): more short requests join it while any of its cut-ins is in flight, up to
            # one batch of prompt tokens per round in all (before: one cut-in at a time, the rest of a burst waited
            # preempt_min tokens of the long prompt each). The long prompt still advances preempt_min tokens between
            # rounds, so it keeps a bounded share and finishes in bounded time however many requests keep arriving
            if len(prefills) >= MULTI_MAX:
                return []
            room = self.join_cap() - long_.round_tok
            return [i for i in order if q[i].est <= min(self.pre_max, room) and not self.img_waits(q[i])]
        # fairness: between cut-in rounds the long prompt advances preempt_min tokens per join-cap batch of cut-in tokens
        # in the last round (a full round: preempt_min; a lone 600-token cut-in: ~1K), so cut-ins take at most
        # join_cap / (join_cap + preempt_min) of the prompt rows (~36 % with the defaults) and the long one finishes
        if long_.cut_at is not None and pos - long_.cut_at < min(self.pre_min, long_.round_tok * self.pre_min / self.join_cap()):
            return []
        return [i for i in order if q[i].est <= self.pre_max and not self.img_waits(q[i])]

    def join_cap(self):  # prompt rows in flight that still share one prefill batch (the idle batch + a tail chunk)
        # (the idle batch only where prompts share batches: gpt-oss's idle chunk is one prompt's call, review pfidle M1)
        return max(self.g.args.prefill_chunk, self.g.args.prefill_chunk_idle if self.multi else 0) + 512

    def batch_order(self, now, prefills, budget=None):
        """Prompts in flight in the order they get rows of a shared prefill batch: least left first, aged (as
        pick_next); a long prompt gets what is left of the batch. Prompts that end within one batch (cut-ins) come
        before longer ones: aged by its wait in the queue, a long prompt in progress for ~45 s sorted ahead of a
        cut-in, took the whole batch and the cut-in waited for all of it (KV in RAM, t8 + 262K: TTFT p50 58 s).
        With --long-share the longest prompt is placed explicitly: first while it is owed rows, else last."""
        cap = self.join_cap()
        left = {id(j): len(j.ids) - max(0, self.e.prefill_pos(j.slot)) for j in prefills}
        def key(j):
            return (left[id(j)] > cap, left[id(j)] - (now - j.t_enq) * self.aging)
        order = sorted(prefills, key=key)
        self.pos0 = None
        self.caps = {}
        if self.long_share > 0 and self.fill and len(prefills) >= 2 and not any(self.reads_alone(j) for j in prefills):
            # full passes: the others by age (oldest first), the longest prompt last, so it
            # takes whatever rows they leave. When they want more than (1 - long_share) of the batch, it leads instead,
            # capped to long_share of the rows (whole 512-row chunks), and they share the rest: every pass is full and
            # the long prompt gets at least its share of every pass (no pass of its own that the others wait out). Not beside a prompt
            # that is read alone: its cap would not hold, and it would lead every pass (the credit rule below shares by passes)
            long_ = max(prefills, key=lambda j: left[id(j)])
            others = sorted((j for j in prefills if j is not long_), key=lambda j: j.t_enq)
            T = min(int(budget), cap - 512) if budget else cap - 512  # (the engine's batch: min(budget, its batch rows))
            keep = max(512, int(self.long_share * T) // 512 * 512)
            self.long_job, self.credit = None, 0.0
            if sum(left[id(j)] for j in others) <= T - keep or left[id(long_)] <= keep:
                return others + [long_]
            self.caps = {id(long_): keep}
            return [long_] + others
        if self.long_share > 0 and len(prefills) >= 2:
            # the longest prompt keeps long_share of the prompt rows: the batch rows it got short of its share since the
            # cut-ins began (credit) put it first in the next batch (the engine then gives it the whole batch), else it
            # goes last and gets what the cut-ins leave (placed last explicitly: by the aged key a long prompt in flight
            # for a while sorted ahead of a 5-8K cut-in, which then waited for all of it)
            long_ = max(prefills, key=lambda j: left[id(j)])
            if long_ is not self.long_job:
                self.long_job, self.credit = long_, 0.0
            order.remove(long_)
            if self.credit > 0:
                order.insert(0, long_)
            else:
                order.append(long_)
            self.pos0 = {id(j): len(j.ids) - left[id(j)] for j in prefills}
        else:
            self.long_job, self.credit = None, 0.0
        return order

    def account(self, prefills, budget):
        """After a batch of batch_order's prompts: the long prompt's credit grows by its share of the batch and shrinks
        by the part of the batch's rows it got, per pass (bounded by one pass either way, so neither side banks a long
        run). Per pass, not per row: a pass costs about the same whatever its rows where passes are copy-bound, and a
        row count let small cut-in batches (a few hundred rows, without the long prompt) take most of the passes (62K
        prompt 28 -> 56 s next to agents)."""
        if self.pos0 is None or self.long_job is None:  # (--fill-passes: no credit to keep)
            return
        if len(prefills) < 2:  # the long prompt ran alone: no cut-in to share with, nothing owed either way
            self.credit, self.pos0 = 0.0, None
            return
        rows = {}
        for j in prefills:
            p0 = self.pos0.get(id(j))
            if p0 is None:
                continue
            p = self.e.prefill_pos(j.slot)
            rows[id(j)] = max(0, (len(j.ids) if p < 0 else min(p, len(j.ids))) - p0)
        tot = sum(rows.values())
        if tot > 0:
            self.credit = min(1.0, max(-1.0, self.credit + self.long_share - rows.get(id(self.long_job), 0) / tot))
        self.pos0 = None
        p = self.e.prefill_pos(self.long_job.slot)
        if p < 0 or p >= len(self.long_job.ids):  # (it ended in this batch: not kept referenced until the next one)
            self.long_job, self.credit = None, 0.0

    def admit_next(self, now, prefills, decoding=0):
        """Index of the queued request to start now, or None. The best candidate that fits the pool
        goes; one that does not fit lets the next ones that fit start before it (backfill) until it
        has waited backfill_wait seconds: then nothing passes it any more.
        A request that does not fit and has waited pause_wait seconds pauses decoding sequences
        (never a prefill) when that makes it fit: the most recently admitted ones first
        (src/common/kv_order.h), whoever they are. Never while a sequence is paused: it resumes first
        (the engines' pause_for does not count paused rooms, can_admit does: a newcomer would take
        the room the paused one waits for, again for every arrival).
        decoding: the replies being decoded; with the prompts in flight they fill the seats of a QE_MAX_SEQS below the
        engine's slots (cap), then everything waits."""
        g, e = self.g, self.e
        if self.cap is not None and decoding + len(prefills) >= self.cap:
            return None
        blocked = None
        for i in self.pick_next(now, prefills):
            j = g.queue[i]
            if blocked is not None and now - blocked.t_enq > self.backfill_wait:
                continue  # starvation guard: nothing passes it any more
            need = len(j.ids) + self.k + 2
            if e.can_admit(need):
                if blocked is not None:
                    g.sched["backfills"] += 1
                    self.note(f"[sched] backfill: {need} tokens start while {len(blocked.ids)} tokens "
                              f"(waiting {now - blocked.t_enq:.1f} s) do not fit")
                return i
            ps = e.pause_state() if hasattr(e, "pause_state") else None
            if ps is not None and ps[1] == 0 and now - j.t_enq >= self.pause_wait:
                if hasattr(e, "protect_ids"):  # [ink-archprot] its archived conversation stays while the copies make room
                    e.set_steering(*j.p.get("steering_sel", STEER_DEFAULT))  # [ink-steer] review L1: its source is keyed by it
                    e.protect_ids(j.ids, j)
                ok = e.pause_for(need, j.prio)  # (any request, by the pool order: the most recently admitted first)
                ps2 = e.pause_state()  # (also after a False: pause_slot may have failed after pausing some)
                if ps2 is not None and ps2[0] > ps[0]:  # (counted and logged only when something was paused)
                    g.sched["pauses"] += 1
                    g.cur_slot = -1  # a paused slot may have been the current single sequence
                    print(f"[sched] {need} tokens (waited {now - j.t_enq:.1f} s): paused {ps2[0] - ps[0]} of the most "
                          f"recently admitted decoding sequences{' to admit it' if ok else ' (then the pause failed: not admitted)'}",
                          flush=True)
                if ok:
                    return i
            if blocked is None:
                blocked = j
        if blocked is not None:
            self.note(f"[sched] no room for {len(blocked.ids) + self.k + 2} tokens next to the running sequences")
        return None


# [win] QE_AHEAD_NEAR (Windows default 1; elsewhere 0): steps keep launching ahead while a thinking forced close may come
# (ThinkControl.near). Under WDDM a step that is not launched ahead waits ~1.3 ms for its graph to start (c=4, 256-token
# replies: a third of the steps); when the close comes, the engine drops the step launched ahead (bdrop / spec_discard,
# its tokens never reach the server), so the replies stay the same.
AHEAD_NEAR = env_int("QE_AHEAD_NEAR", 1 if sys.platform == "win32" else 0) != 0
QA_SHARE_MIN = 0.10  # --prefill-share-min default for the 27B (the decoders' floor share; 0.15 measured slower at 16 in flight)
QA_SHARE_MIN_MULTI = 0.10  # Flash-Next (shared prefill batches): fixed 0.10 / 0.15 equal at 4 / 16 in flight (0.10 mean 0.43 vs 0.50 s), 0.25 slower
PARK_RESERVE = 2  # --park-reserve default: seats kept for prompts while replies wait parked ([q27-park-c])
PARK_RESERVE_MULTI = 4  # the same with shared prefill batches (Flash-Next, [qfn-ttft-park]: c32 / c64 p95 0.87 / 0.80 -> 0.64 / 0.65 s)
QA_TAU = 2.0  # s: the window of the decoders' floor share (queue-aware split, --prefill-share-min)
CUTIN_ROWS = 32768  # --cutin-images 2: four images of 8 megapixels. The engine's table of image rows (pinned host RAM, 4 KB a row on Qwen4) doubles when it is full and never shrinks
MULTI_MAX = 8  # prompts in flight that share prefill batches (the engine's FLASH_MAX_PREFILLS default)
PAUSE_WAIT = 3.0  # --pause-wait default (s): how long a request that does not fit waits before it pauses others
LONG_SHARE = 0.5  # --long-share default where passes are copy-bound (the knee for short appends)
PASS_BOUND_CHUNK = 4096  # the prefill chunk while others decode on pass-bound servers (measured)
