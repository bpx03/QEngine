"""Server entry: build_app (FastAPI app: health / models / props / steering, then the OpenAI and Anthropic
routes), the start-up log and main(). server/app.py is the compatibility entry that runs main()."""
import asyncio
import faulthandler
import gc
import os
import signal
import sys
import time

from fastapi import FastAPI
import uvicorn

from core import routes_anthropic, routes_openai
from core.args import parse_args, replica_layout
from core.generator import Generator
from core.runtime import ROOT, hard_exit, version_info
from core.scheduler import seats_of
from engine import EngineRefused
from qe_env import env_float, env_int, env_str, ready_line, set_env


DISK_FLUSH_S = env_float("QE_DISK_FLUSH_S", 600.0)  # Flash-Next --disk-cache: how long the exit waits for the queued files


def build_app(gen: Generator, args):
    app = FastAPI()
    model_name = args.served_name
    gen.steer = gen.engine.steer_info()  # activation steering vectors loaded by the engine (server/steering.py)

    @app.get("/v1/steering")
    async def steering():
        return gen.steer

    vprobe = {"running": False}

    def vision_probe():  # [i127-vision-oom] one small encode of a broken encoder, off the event loop
        try:
            if gen.vision_lock.acquire(blocking=False):  # (a request encoding now: its own retry counts)
                try:
                    gen.vision.selftest()
                finally:
                    gen.vision_lock.release()
        except Exception as ex:
            print(f"vision: /health probe failed: {ex!r}", flush=True)
        finally:
            vprobe["running"] = False

    @app.get("/health")
    async def health():
        v = gen.vision
        if v is None:
            return {"status": "ok"}
        # [i127-vision-oom] a broken encoder shows here (HTTP 200: text is served; the router reads "vision") and is
        # probed again at most every QE_VISION_RETRY_S
        if v.retry_due() and not vprobe["running"]:
            vprobe["running"] = True
            asyncio.get_running_loop().run_in_executor(None, vision_probe)
        if v.broken_at is not None:
            return {"status": "degraded", "vision": "broken", "error": v.broken_msg()}
        return {"status": "ok", "vision": "ok"}

    def limits():
        """What a client needs to size its requests (vLLM / llama.cpp field names where they exist)."""
        e = gen.engine
        return {"max_model_len": e.max_t,                   # prompt + reply tokens of one conversation (vLLM)
                "max_num_seqs": seats_of(e, gen.args),      # conversations served at once: sequence slots (vLLM)
                "max_prompt_tokens": max(e.slots) - gen.args.mtp_k - 2,  # longer prompts: 400 context_length_exceeded
                "max_output_tokens": None,                  # no server cap: a reply may fill the rest of the context
                "kv_pool_tokens": e.pool_tokens,            # KV pool of all slots together
                "kv_cache": "ram" if e.kv_in_ram else "vram"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "qengine",
                                            "input_modalities": ["text", *["image"] * (gen.vision is not None), *["video"] * bool(getattr(gen.vision, "video", False))],
                                            **limits()}]}

    @app.get("/props")
    async def props():  # llama.cpp-style server properties (slot count and context for tools that read /props)
        lim = limits()
        sd = getattr(gen.engine, "slot_dyn", None)  # [dyn-slots-r1] the engine thread's last snapshot (pool_info)
        # slots_active: slots whose state block is claimed now (holding a conversation or ready for one), not the
        # conversations running; slots_peak: its highest value. ([dyn-slots-r1fix] review L6: .get, an older library may
        # return fewer counters)
        dyn = {"slots_active": sd.get("active"), "slots_peak": sd.get("peak")} if sd else {}
        return {"model_alias": model_name, "total_slots": lim["max_num_seqs"], **dyn,
                "default_generation_settings": {"n_ctx": lim["max_model_len"]},
                "modalities": {"vision": gen.vision is not None},
                "metrics_port": args.metrics_port, **lim}   # live monitoring port (/api/stats), 0 = off

    routes_openai.add_routes(app, gen, args, model_name)
    routes_anthropic.add_routes(app, gen, args, model_name)

    return app


def ready_line_of(gen, args):
    """[ready-line] the uniform ready line (qe_env.ready_line) from what /v1/models reports (limits() in build_app)."""
    e = gen.engine
    return ready_line(args.served_name, e.max_t, seats_of(e, args), bool(getattr(e, "kv_in_ram", False)), args.host, args.port)


def start_log(args):
    """The persistent log (server/logtee.py), before the engine loads; a header with the build and settings."""
    lf = args.log_file
    if not lf or lf in ("0", "off", "none"):
        return
    import logtee
    import sys
    path = logtee.default_path(args.served_name or "qengine") if lf == "auto" else os.path.expanduser(lf)
    version, build = version_info(args.engine_lib or env_str("QE_LIB"))
    env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                   if k.startswith(("QE_", "FLASH_", "CUDA_VISIBLE", "CUDA_MODULE")))
    header = (f"==== qengine server start: QEngine {version}, pid {os.getpid()}, build {build} ({os.path.realpath(ROOT)}), log {path}\n"
              f"argv: {' '.join(sys.argv)}\nenv: {env}")
    try:
        if env_str("FLASH_PAR_FALLBACK"):  # (the engine restarted itself in pp: the first start's tee is still running)
            logtee.reattach(header)
        else:
            logtee.install(path, args.log_mb, 3, header)
    except Exception as ex:  # never keep the server from starting
        print(f"persistent log off: {ex}", flush=True)


def main():
    # DSV4 (DeepSeek-V4.1-Flash from a GGUF split set, e.g. Maya-S): its own server module (one sequence, DeepSeek
    # prompt format); the 27B / Flash-Next path below is unchanged
    # [shared-srv] since 2026-11-18 DSV4 runs in this server (model profile "dsv4", server/dsv4_engine.py);
    # QE_DSV4_LEGACY=1 = the off-switch: the old module as before
    if "--model" in sys.argv[1:-1] and env_str("QE_DSV4_LEGACY", "0") not in ("", "0"):
        md = sys.argv[sys.argv.index("--model") + 1]
        try:   # (the DSV4 modules are not in the public export: without them this path is skipped)
            import dsv4_gguf
        except ImportError:
            dsv4_gguf = None
        if dsv4_gguf is not None and dsv4_gguf.is_dsv4_dir(md):
            import dsv4_app
            return dsv4_app.main(sys.argv[1:], version_info)   # (version + build for qetop's header: [dsv4-qetop])
    args = parse_args()
    if args.uds:  # [qwen4-replica] a worker ends with its router (no orphaned engine on a card)
        from core import replica
        replica._pdeathsig()
    sizes, rwhy = replica_layout(args)
    if len(sizes) >= 2:  # [qwen4-replica] the router process: no engine here, N worker processes (server/core/replica.py)
        from core import replica
        if getattr(args.profile, "q35", False):  # [q4-dfl-fetch] (review M1) the drafter once here, not N downloads
            import dflash_fetch
            p = dflash_fetch.resolve(args.model, "q35", devices=args.devices or env_str("QE_DEVICES"))
            if p and getattr(args, "env0", None) is not None and os.environ.get("FLASH_DFLASH_MODEL") == p:
                args.env0["FLASH_DFLASH_MODEL"] = p  # (spawn_one copies env0, not os.environ)
        start_log(args)
        print("QEngine %s (build %s)" % version_info(args.engine_lib or env_str("QE_LIB")), flush=True)
        return replica.main(args, sizes, rwhy)
    start_log(args)
    print("QEngine %s (build %s)" % version_info(args.engine_lib or env_str("QE_LIB")), flush=True)
    if not env_str("FLASH_PAR_FALLBACK"):  # (the pp restart: the first start logged them)
        for line in args.ignored_start:
            print(line, flush=True)
    if args.profile.is_glm:  # GLM (round 18 fix of the master merge): only the assets step it had on its branch; the
        import assets          # 27B checkpoint-format check refused GLM's sharded checkpoint, DFlash2 / LSA are 27B-only
        assets.ensure(args.model)
    elif getattr(args.profile, "is_dsv4", False):  # DSV4: GGUF weights, no assets
        pass
    elif getattr(args.profile, "is_inkling", False):  # [ink-srv-capi] Inkling 2: its own checkpoint (+ mtp.safetensors), no assets
        pass
    elif getattr(args.profile, "is_mistral5", False):  # Mistral 5: the vendor's checkpoint, no assets
        pass
    elif getattr(args.profile, "is_glimmer", False):  # Muse Glimmer 1.5: the vendor's checkpoints (the engine finds the drafter), no assets
        pass
    elif args.profile.is_gptoss:  # [srv-gptoss] gpt-oss: its own MXFP4 checkpoint (the engine checks it), no assets
        # [gptoss-rel1] features the gpt-oss engine does not offer in the server (1.5): said at the start, never a stop
        if env_str("GPTOSS_DFLASH"):  # (blocker 18) the server never drafts with it: loading it would only cost pool rows
            print(f"[server] gpt-oss: GPTOSS_DFLASH={env_str('GPTOSS_DFLASH')} ignored: the server does not use the DFlash "
                  "drafter yet (engine tool only); lookup drafts stay on", flush=True)
            os.environ.pop("GPTOSS_DFLASH", None)
        if getattr(args, "disk_cache", ""):
            print(f"[server] gpt-oss: --disk-cache {args.disk_cache} ignored: the gpt-oss engine keeps its prompt cache in "
                  "VRAM and host RAM only (lost at a restart)", flush=True)
            args.disk_cache = ""
    elif args.profile.is_flash and getattr(args.profile, "q35", False):
        # [q4-dfl-fetch] Qwen4-35B-A3B: the DFlash2 drafter found or fetched once (pinned revision + sha256) like the 27B's;
        # a model directory downloaded from its HF repo has none, so a start without it decoded with MTP drafts only
        # (1 card c=1 about 0.6x). FLASH_DFLASH=0 / QE_FETCH_ASSETS=0: nothing fetched. Never a stop. (A replica worker:
        # the router resolved it once and handed FLASH_DFLASH_MODEL on, so this finds it at once: review M1)
        import dflash_fetch
        dflash_fetch.resolve(args.model, "q35", devices=args.devices or env_str("QE_DEVICES"), fetch=not args.uds)
    elif not args.profile.is_flash:  # 27B: tuned MTP head + draft vocabulary from the latest release if missing
        import assets
        why = assets.check_27b_format(args.model)
        if why:
            sys.exit(print(f"[server] {why}", flush=True) or 3)
        assets.ensure(args.model)
        import dflash_fetch  # DFlash2 drafter checkpoint: found or fetched once (pinned revision + sha256); never a stop
        dflash_fetch.resolve(args.model)
        if args.lsa == "auto":  # find / fetch / convert the released map; any failure: full attention, never a stop
            import lsa_map
            path = lsa_map.resolve("auto", args.model)
            if path:
                set_env("QE_LSA", path)  # (a fetch thread may still run: ENV_LOCK, review FX11-L1)
    try:  # kill -USR1 <pid>: Python stacks of every thread (the native ones: gdb -p <pid>)
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    except Exception:
        pass
    try:
        gen = Generator(args)
    except EngineRefused as ex:  # (exit 3 = a refused start, as the engine's own load-time stops; review Flash-Next M7)
        print(f"qengine: {ex}", file=sys.stderr, flush=True)
        hard_exit(3)
    # what is there now stays: Python's collector must not go through it again and again (25-30 ms in which nothing runs, every
    # 15 to 50 turns of a long conversation). QE_GC_FREEZE=0: as before
    if env_int("QE_GC_FREEZE", 1):
        gc.collect()
        gc.freeze()

    class Server(uvicorn.Server):  # SIGTERM / SIGINT: end the requests first, then uvicorn's wait for the streams
        def handle_exit(self, sig, frame):
            if not gen.stopping:
                gen.stop_requests()
            super().handle_exit(sig, frame)

        async def startup(self, sockets=None):
            # [ready-line] once the port listens (uvicorn sets started only after a successful bind); a replica worker
            # behind the router (--uds) stays quiet: the router prints the server's line when every replica serves
            await super().startup(sockets=sockets)
            if self.started and not self.should_exit and not args.uds:
                print(ready_line_of(gen, args), flush=True)

    # uvicorn (>= 0.29) re-raises the SIGTERM / SIGINT it caught once its run() ends, against the handlers that were
    # in place before it: with the default ones the process died right there, so the conversations were never saved
    # to --disk-cache at shutdown (docker stop) and the stats were not written. A no-op handler takes that re-raise;
    # a signal during the save below ends the process at once (a second docker stop / Ctrl-C).
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: None)
    if args.uds:  # [qwen4-replica] a replica worker behind the router
        if args.uds.startswith("tcp:"):  # [win] replica worker on a localhost TCP port (no Unix sockets on Windows)
            Server(uvicorn.Config(build_app(gen, args), host="127.0.0.1", port=int(args.uds[4:]), log_level="warning")).run()
        else:
            Server(uvicorn.Config(build_app(gen, args), uds=args.uds, log_level="warning")).run()
    else:
        Server(uvicorn.Config(build_app(gen, args), host=args.host, port=args.port, log_level="warning")).run()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda n, f: hard_exit(128 + n))
    gen.metrics.save()
    # uvicorn returns after SIGTERM / SIGINT: save the live conversations before exiting
    if args.disk_cache:
        t0 = time.time()
        gen.run_on_engine(gen.engine.persist)
        # Flash-Next queues its files: wait for them (bounded: a hung disk must not hold the exit), then what a full archive
        # could not take before those writes let go of their memory
        flushed = gen.engine.disk_flush(DISK_FLUSH_S)
        if flushed and "qe_disk_flush" in gen.engine.fns:
            gen.run_on_engine(gen.engine.persist)
            flushed = gen.engine.disk_flush(DISK_FLUSH_S)
        if not flushed:
            print(f"shutdown: disk cache writes still running after {DISK_FLUSH_S:.0f}s, not waiting (the unfinished file is dropped at the next start)", flush=True)
        print(f"shutdown: slots saved in {time.time() - t0:.1f}s", flush=True)
    gen.engine.set_exit_hook(None)
    if hasattr(gen.engine, "end"):
        gen.engine.end()
    # end here, as the re-raised signal did before: no interpreter / CUDA teardown while engine threads still run
    sys.stdout.flush()
    sys.stderr.flush()
    hard_exit(0)
