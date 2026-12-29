"""CPU-only, no network: the 27B release-asset download on first start (server/assets.py) against a local HTTP server.
download + sha ok, sha mismatch refused, cached reuse without network, offline warning, QE_FETCH_ASSETS=0,
the model dir left untouched, an explicit QE_MTP_FILE respected, an INT8 checkpoint keeping its own MTP head.
  python tests/test_assets.py
"""
import contextlib
import hashlib
import http.server
import io
import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import assets  # noqa: E402

FILES = {"model_mtp_ft.safetensors": os.urandom(12 << 20), "token_rank.bin": os.urandom(4096)}


class Handler(http.server.BaseHTTPRequestHandler):
    files = {}
    hits = []

    def do_GET(self):
        name = self.path.rsplit("/", 1)[-1]
        Handler.hits.append(name)
        if name not in self.files:
            self.send_error(404)
            return
        b = self.files[name]
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


def serve(files, sums=None):
    sums = sums or {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
    Handler.files = dict(files, SHA256SUMS="".join(f"{h}  {n}\n" for n, h in sums.items()).encode())
    Handler.hits = []


def run(model_dir, cache, base, env=None):
    env = {} if env is None else env
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        used = assets.ensure(model_dir, env=env, cache=cache, base=base, timeout=5)
    return used, env, out.getvalue()


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/rel"
    tmp = tempfile.mkdtemp(prefix="qe_assets_")
    model = os.path.join(tmp, "model")
    os.makedirs(model)
    os.chmod(model, 0o555)  # read-only, as the Docker mount
    cache = os.path.join(tmp, "cache")
    os.environ.pop("QE_FETCH_ASSETS", None)

    # 1. download + sha ok: both files land in the cache, the env points at them, progress lines for the big one
    serve(FILES)
    used, env, log = run(model, cache, base)
    assert set(used) == set(FILES), (used, log)
    for n, b in FILES.items():
        assert open(os.path.join(cache, n), "rb").read() == b
    assert env["QE_MTP_FILE"] == os.path.join(cache, "model_mtp_ft.safetensors")
    assert env["QE_TOKEN_RANK_FILE"] == os.path.join(cache, "token_rank.bin")
    assert "downloaded model_mtp_ft.safetensors (13 MB)" in log and "sha256 ok" in log, log
    assert log.count("% of") >= 5, log
    assert os.listdir(model) == [] and not [f for f in os.listdir(cache) if ".part" in f]
    print("download + sha ok: pass")

    # 2. cached reuse: no request at all, even with the server gone from the URL
    used, env, log = run(model, cache, "http://127.0.0.1:9/none")
    assert set(used) == set(FILES) and log.count("using cached") == 2 and "warning" not in log, log
    print("cached reuse (no network): pass")

    # 3. sha mismatch: the corrupted cached copy is not used, the re-download with a wrong sum is refused
    with open(os.path.join(cache, "token_rank.bin"), "r+b") as f:
        f.write(b"\0\0\0\0")
    bad = {n: hashlib.sha256(b).hexdigest() for n, b in FILES.items()}
    bad["token_rank.bin"] = "0" * 64
    serve(FILES, bad)
    used, env, log = run(model, cache, base)
    assert "token_rank.bin" not in used and "QE_TOKEN_RANK_FILE" not in env, (used, log)
    assert "sha256 mismatch" in log and "full draft vocabulary" in log and "stock MTP head" not in log, log
    assert used.get("model_mtp_ft.safetensors"), log  # the good one still used from the cache
    assert not os.path.exists(os.path.join(cache, "token_rank.bin.part%d" % os.getpid()))
    print("sha mismatch refused: pass")

    # 4. offline (connection refused): a warning with the manual commands, nothing set, no exception
    used, env, log = run(model, os.path.join(tmp, "cache2"), "http://127.0.0.1:9/none")
    assert used == {} and env == {}, (used, env)
    assert "warning" in log and "stock MTP head" in log and "curl -LO" in log and "sha256sum -c" in log, log
    print("offline warning: pass")

    # 5. QE_FETCH_ASSETS=0: no request, the warning
    serve(FILES)
    os.environ["QE_FETCH_ASSETS"] = "0"
    try:
        used, env, log = run(model, os.path.join(tmp, "cache3"), base)
    finally:
        del os.environ["QE_FETCH_ASSETS"]
    assert used == {} and Handler.hits == [] and "QE_FETCH_ASSETS=0" in log and "warning" in log, (Handler.hits, log)
    print("QE_FETCH_ASSETS=0: pass")

    # 6. files present in the model dir / QE_MTP_FILE given: nothing to do
    serve(FILES)
    used, env, log = run(model, os.path.join(tmp, "cache4"), base, {"QE_MTP_FILE": "/x", "QE_TOKEN_RANK_FILE": "/y"})
    assert used == {} and Handler.hits == [] and log == "", log
    os.chmod(model, 0o755)
    for n in FILES:
        open(os.path.join(model, n), "wb").close()
    used, env, log = run(model, os.path.join(tmp, "cache4"), base)
    assert used == {} and Handler.hits == [] and log == "", log
    print("present / explicit: pass")

    # 7. INT8 checkpoint (quantization_config num_bits 8): its own MTP head, only the draft ranking is fetched;
    #    QE_INT8_MTP_FT=1 takes the fine-tuned head again
    m8 = os.path.join(tmp, "model8")
    os.makedirs(m8)
    with open(os.path.join(m8, "config.json"), "w") as f:
        f.write('{"quantization_config": {"config_groups": {"group_0": {"weights": {"num_bits": 8}}}}}')
    serve(FILES)
    used, env, log = run(m8, os.path.join(tmp, "cache5"), base)
    assert set(used) == {"token_rank.bin"} and "QE_MTP_FILE" not in env and "own MTP head" in log, (used, log)
    assert "model_mtp_ft.safetensors" not in Handler.hits, Handler.hits
    assert assets.weight_bits(m8) == 8 and assets.weight_bits(model) is None
    os.environ["QE_INT8_MTP_FT"] = "1"
    try:
        used, env, log = run(m8, os.path.join(tmp, "cache5"), base)
    finally:
        del os.environ["QE_INT8_MTP_FT"]
    assert "model_mtp_ft.safetensors" in used and env["QE_MTP_FILE"].endswith("model_mtp_ft.safetensors"), (used, log)
    print("INT8 checkpoint MTP head: pass")

    # 8. format check of the checkpoint headers: what the loader would misread stops the start
    import json
    import struct

    def ckpt(tensors, name="fmt", shards=False):
        d = os.path.join(tmp, name)
        os.makedirs(d, exist_ok=True)
        if shards:
            open(os.path.join(d, "model-00001-of-00002.safetensors"), "wb").close()
            return d
        hdr, off, blob = {}, 0, b""
        for k, (dt, shape, raw) in tensors.items():
            hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
            off += len(raw)
            blob += raw
        h = json.dumps(hdr).encode()
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + blob)
        return d

    N, K = 16, 2048
    centred = bytes([128]) * (N * K)
    def m8(q=centred, s_cols=K // 128, ks=K, extra=None, kv=True, pdt="I32", pshape=None):
        t = {"a.weight_packed": (pdt, pshape or [N, K // 4], q), "a.weight_scale": ("BF16", [N, s_cols], bytes(2 * N * s_cols)),
             "a.weight_shape": ("I64", [2], struct.pack("<2q", N, ks))}
        if kv:
            t["l.k_scale"] = ("BF16", [1], bytes(2))
        t.update(extra or {})
        return t
    good = ckpt(m8(), "good")
    env = {}
    assert assets.check_27b_format(good, env) is None and env == {}, env
    for name, t, want in [("g64", m8(s_cols=K // 64), "group size"), ("zp", m8(extra={"a.weight_zero_point": ("BF16", [1], bytes(2))}), "asymmetric"),
                          ("signed", m8(q=bytes(N * K)), "w + 128"), ("byte", m8(pdt="I8", pshape=[N, K]), "weight_packed is I8")]:
        why = assets.check_27b_format(ckpt(t, name), {})
        assert why and want in why, (name, why)
    # [gh35-w4-dtype] issue #35: an NVFP4 pack (U8 packed, F8_E4M3 per-16 scales), rows that differ, a short byte range
    nv = {"a.weight_packed": ("U8", [N, K // 2], bytes(N * K // 2)), "a.weight_scale": ("F8_E4M3", [N, K // 16], bytes(N * K // 16))}
    why = assets.check_27b_format(ckpt(nv, "nvfp4"), {})
    assert why and "weight_packed is U8 [16, 1024]" in why, why
    for name, t, want in [("rows", m8(extra={"a.weight_scale": ("BF16", [N // 2, K // 128], bytes(N * K // 128))}), "different row counts"),
                          ("short", m8(q=centred[: N * K // 2]), "holds 16384 bytes")]:
        why = assets.check_27b_format(ckpt(t, name), {})
        assert why and want in why, (name, why)
    assert "sharded" in assets.check_27b_format(ckpt({}, "shards", shards=True), {})
    # issue #35 follow-up: a header entry the checks cannot read refuses (it used to log "format check skipped" and start)
    def broken(name, edit):
        d = ckpt(m8(), name)
        fp = os.path.join(d, "model.safetensors")
        raw = open(fp, "rb").read()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        edit(hdr)
        h = json.dumps(hdr).encode()
        with open(fp, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + raw[8 + n:])
        return d
    for name, edit, want in [("nodtype", lambda h: h["a.weight_packed"].pop("dtype"), "a.weight_packed: header entry has no dtype"),
                             ("noshape", lambda h: h["a.weight_scale"].update(shape=None), "a.weight_scale: shape is null"),
                             ("nullent", lambda h: h.update({"a.weight_packed": None}), "a.weight_packed: header entry is null"),
                             ("wsoff", lambda h: h["a.weight_shape"].pop("data_offsets"), "a.weight_shape: header entry has no data_offsets")]:
        why = assets.check_27b_format(broken(name, edit), {})
        assert why and want in why and "format check skipped" not in why, (name, why)
    env = {}
    assert assets.check_27b_format(ckpt(m8(kv=False), "nokv"), env) is None and env == {"QE_KV_FP8": "0"}, env
    env = {"QE_KV_SCALES": "x"}
    assert assets.check_27b_format(ckpt(m8(kv=False), "nokv"), env) is None and "QE_KV_FP8" not in env
    print("checkpoint format check: pass")

    # review FX11-L1: a fetch thread opens its connections under qe_env.ENV_LOCK (getaddrinfo / OpenSSL read the
    # environment), and the start's environment writes take the same lock, so a write never runs beside a set-up
    import qe_env
    import urllib.request
    seen, real = [], urllib.request.urlopen
    urllib.request.urlopen = lambda *a, **k: (seen.append(qe_env.ENV_LOCK.locked()), real(*a, **k))[1]
    try:
        serve(FILES)
        fresh = os.path.join(tmp, "model_lock")
        os.makedirs(fresh)
        used, env, log = run(fresh, os.path.join(tmp, "cache_lock"), base)
    finally:
        urllib.request.urlopen = real
    assert set(used) == set(FILES) and len(seen) == 3 and all(seen), (seen, log)
    done = threading.Event()
    with qe_env.ENV_LOCK:
        w = threading.Thread(target=lambda: (qe_env.set_env("QE_X_TEST", "1", env), done.set()))
        w.start()
        assert not done.wait(0.2), "set_env wrote while the lock was held"
    assert done.wait(5) and env["QE_X_TEST"] == "1"
    # a stalled holder never holds the start: the write goes on after WRITE_WAIT_S
    qe_env.WRITE_WAIT_S, wait0 = 0.2, qe_env.WRITE_WAIT_S
    try:
        with qe_env.ENV_LOCK:
            qe_env.set_env("QE_X_TEST", "2", env)
        assert env["QE_X_TEST"] == "2"
    finally:
        qe_env.WRITE_WAIT_S = wait0
    import dflash_fetch
    import lsa_map
    assert dflash_fetch.fetch_open is qe_env.fetch_open and lsa_map.fetch_open is qe_env.fetch_open
    assert dflash_fetch.set_env is qe_env.set_env
    print("environment writes vs fetch connections (ENV_LOCK): pass")

    # [qformats] an imported checkpoint whose qengine_import.json rules an extra out: that one is not fetched
    imp = os.path.join(tmp, "imported")
    os.makedirs(imp)
    with open(os.path.join(imp, "qengine_import.json"), "w") as f:
        f.write('{"use_release_assets": {"mtp_ft": false, "token_rank": true}}')
    serve(FILES)
    used, env, log = run(imp, os.path.join(tmp, "cache_imp"), base)
    assert set(used) == {"token_rank.bin"} and "QE_MTP_FILE" not in env, (used, env, log)
    assert "model_mtp_ft.safetensors: not fetched" in log and "model_mtp_ft.safetensors" not in Handler.hits, log
    print("imported checkpoint extras decision: pass")
    # the address is that of a release that has the files: "latest" lost them with 2.5.0, and nobody noticed until 2.7.2
    assert assets.DEFAULT_URL.endswith("/releases/download/v2.4.0"), assets.DEFAULT_URL
    print("pinned release: pass")
    srv.shutdown()
    print("ALL PASS")


if __name__ == "__main__":
    main()
