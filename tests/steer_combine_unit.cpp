// CPU-only unit test of the rank-2 combine (src/steer.h): the sidecar's combine parsing and every
// validation refusal (nesting, mode / layer-range match, second_file / second_scale), the fold
// (project takes sqrt of second_scale, add is linear; scale 1 folds bit-identically to the solo
// direction), the orthogonality guard (steer_combine_max_cos + the load-time warning), steer_pack2's
// zero fill, steer_second_path's resolution, and the QE_STEER_DIR claim-deferral (combiner loads ->
// the second is dropped; a failed combiner releases its second; the A->B->C chain collapses to B
// carrying C). Synthetic control-vector GGUFs + sidecars in a temp dir; no model, no GPU.
#include "common/steer.h"

#include <fcntl.h>
#include <unistd.h>

static int fails = 0;
#define EXPECT(c)                                                               \
    do {                                                                        \
        if (!(c)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
            ++fails;                                                            \
        }                                                                       \
    } while (0)

#define EXPECT_THROWS(expr, sub)                                                          \
    do {                                                                                  \
        bool threw_ = false;                                                             \
        try { (void)(expr); }                                                             \
        catch (const std::exception& e_) {                                               \
            threw_ = true;                                                               \
            if (std::string(e_.what()).find(sub) == std::string::npos) {                 \
                fprintf(stderr, "FAIL %s:%d: threw, but not '%s': %s\n", __FILE__,       \
                        __LINE__, sub, e_.what());                                       \
                ++fails;                                                                 \
            }                                                                            \
        }                                                                                \
        if (!threw_) {                                                                   \
            fprintf(stderr, "FAIL %s:%d: no throw (expected '%s')\n", __FILE__,          \
                    __LINE__, sub);                                                      \
            ++fails;                                                                     \
        }                                                                                \
    } while (0)

static const int H = 8;      // the test checkpoint's hidden size
static const int LAYERS = 4; // layers 0..3; the test directions live at layers 1..2

// ---- synthetic control-vector GGUFs (the format parse_gguf reads: v3, string + int KVs, F32 tensors) ----
static void put_u32(std::string& b, uint32_t v) { b.append((const char*)&v, 4); }
static void put_u64(std::string& b, uint64_t v) { b.append((const char*)&v, 8); }
static void put_str(std::string& b, const std::string& s) { put_u64(b, s.size()); b += s; }

// dirs: (layer, values) pairs; layer_count = the number of them; data 32-byte aligned like the real files
static void write_gguf(const std::string& path, const std::vector<std::pair<int, std::vector<float>>>& dirs) {
    std::string kv, ti, b;
    put_str(kv, "general.architecture"); put_u32(kv, 8); put_str(kv, "controlvector");
    put_str(kv, "controlvector.layer_count"); put_u32(kv, 4); put_u32(kv, (uint32_t)dirs.size());
    std::vector<size_t> offpos;
    for (auto& d : dirs) {
        put_str(ti, "direction." + std::to_string(d.first));
        put_u32(ti, 1);           // ndim
        put_u64(ti, (uint64_t)H); // dim
        put_u32(ti, 0);           // F32
        offpos.push_back(ti.size());
        put_u64(ti, 0);           // the offset, patched below
    }
    b += "GGUF";
    put_u32(b, 3);
    put_u64(b, dirs.size()); // nt
    put_u64(b, 2);           // nkv
    b += kv;
    size_t ti0 = b.size();
    b += ti;
    while (b.size() % 32) b += '\0'; // the data alignment (default 32)
    for (size_t i = 0; i < dirs.size(); i++) {
        uint64_t off = (uint64_t)(i * (size_t)H * 4);
        memcpy(&b[ti0 + offpos[i]], &off, 8);
        const float* f = dirs[i].second.data();
        b.append((const char*)f, (size_t)H * 4);
    }
    FILE* fp = fopen(path.c_str(), "wb");
    fwrite(b.data(), 1, b.size(), fp);
    fclose(fp);
}

static void write_text(const std::string& path, const std::string& s) {
    FILE* fp = fopen(path.c_str(), "wb");
    fwrite(s.data(), 1, s.size(), fp);
    fclose(fp);
}

// the sidecar's required documentation fields + any extra members
static std::string sidecar(const std::string& mode, const std::string& extra = "") {
    std::string s = "{\"direction\": \"unit-test direction\", \"effects\": {\"intended\": \"unit test\"}, \"mode\": \"" + mode + "\"";
    if (!extra.empty()) s += ", " + extra;
    return s + "}";
}

// unit basis directions (e_which) at layers lo..hi: orthogonal unit vectors per layer by construction
static std::vector<std::pair<int, std::vector<float>>> dirs(int which, int lo = 1, int hi = 2) {
    std::vector<std::pair<int, std::vector<float>>> d;
    for (int L = lo; L <= hi; L++) {
        std::vector<float> v(H, 0.f);
        v[which] = 1.f;
        d.push_back({L, v});
    }
    return d;
}

static std::string tmpdir(const char* prefix) {
    const char* b = getenv("TMPDIR");
    std::string t = std::string(b && *b ? b : "/tmp") + "/" + prefix + "XXXXXX";
    std::vector<char> v(t.begin(), t.end());
    v.push_back(0);
    if (!mkdtemp(v.data())) { perror("mkdtemp"); exit(2); }
    return v.data();
}

int main() {
    const std::string D = tmpdir("sc_unit_");

    // ---- the happy combine ----
    write_gguf(D + "/a.gguf", dirs(0));
    write_gguf(D + "/b.gguf", dirs(1));
    write_text(D + "/a.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\", \"name\": \"comb\"}"));
    write_text(D + "/b.json", sidecar("project"));
    qsteer::SteerSpec comb = qsteer::steer_load(D + "/a.gguf", "", H, LAYERS, "");
    EXPECT(comb.name == "comb");
    EXPECT(!comb.w2.empty() && comb.w2.size() == comb.w.size());
    EXPECT(comb.combine_note.find("rank-2 combine") != std::string::npos);
    // second_scale 1, project: sqrt(1) = 1 -> w2 bit-identical to the second direction's solo fold
    qsteer::SteerSpec solo = qsteer::steer_load(D + "/b.gguf", "", H, LAYERS, "");
    EXPECT(comb.w2 == solo.w);
    EXPECT(qsteer::steer_combine_max_cos(comb, LAYERS, H) < 1e-6); // e0 . e1 = 0 per layer
    std::vector<qsteer::SteerSpec> vs{comb};
    EXPECT(qsteer::steer_info_json(vs, 0).find("\"combine2\": true") != std::string::npos);

    // ---- a plain vector is untouched: no w2, combine2 false, pack2 zero-fills its row ----
    EXPECT(solo.w2.empty());
    std::vector<qsteer::SteerSpec> one{solo};
    EXPECT(qsteer::steer_info_json(one, 0).find("\"combine2\": false") != std::string::npos);
    std::vector<float> p2 = qsteer::steer_pack2({comb, solo});
    EXPECT(p2.size() == 2 * (size_t)comb.w.size());
    bool head = true, tail = true;
    for (size_t i = 0; i < comb.w.size(); i++) head &= (p2[i] == comb.w2[i]);
    for (size_t i = comb.w.size(); i < p2.size(); i++) tail &= (p2[i] == 0.f);
    EXPECT(head && tail);

    // ---- second_scale folds PER MODE (w2 is [2 modes][layers][hidden], LAYERS*H floats per
    // mode): the add region takes the linear factor (scale 4 -> x4), the project region the
    // sqrt (scale 4 -> x2) — a request may run the vector in either mode ----
    write_gguf(D + "/a4.gguf", dirs(0));
    write_text(D + "/a4.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\", \"second_scale\": 4}"));
    qsteer::SteerSpec r4 = qsteer::steer_load(D + "/a4.gguf", "", H, LAYERS, "");
    const size_t region = (size_t)LAYERS * H;
    bool fold = r4.w2.size() == solo.w.size();
    for (size_t i = 0; i < region; i++) fold &= (r4.w2[i] == solo.w[i] * 4.f);              // add region: linear
    for (size_t i = region; i < solo.w.size(); i++) fold &= (r4.w2[i] == solo.w[i] * 2.f);  // project region: sqrt
    EXPECT(fold);
    write_gguf(D + "/aa.gguf", dirs(0));
    write_gguf(D + "/bb.gguf", dirs(1));
    write_text(D + "/aa.json", sidecar("add", "\"combine\": {\"second_file\": \"bb.gguf\", \"second_scale\": 4}"));
    write_text(D + "/bb.json", sidecar("add"));
    qsteer::SteerSpec ra = qsteer::steer_load(D + "/aa.gguf", "", H, LAYERS, "");
    qsteer::SteerSpec sola = qsteer::steer_load(D + "/bb.gguf", "", H, LAYERS, "");
    bool fold_a = ra.w2.size() == sola.w.size();
    for (size_t i = 0; i < region; i++) fold_a &= (ra.w2[i] == sola.w[i] * 4.f);
    for (size_t i = region; i < sola.w.size(); i++) fold_a &= (ra.w2[i] == sola.w[i] * 2.f);
    EXPECT(fold_a);

    // ---- the validation refusals ----
    // nesting: the second file's own sidecar carries a combine -> refused (also directly with allow_combine false)
    write_gguf(D + "/n1.gguf", dirs(0));
    write_gguf(D + "/n2.gguf", dirs(1));
    write_text(D + "/n2.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\"}"));
    write_text(D + "/n1.json", sidecar("project", "\"combine\": {\"second_file\": \"n2.gguf\"}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/n1.gguf", "", H, LAYERS, ""), "nested combine refused");
    EXPECT_THROWS(qsteer::steer_load(D + "/n2.gguf", "", H, LAYERS, "", false), "nested combine refused");

    // mode mismatch
    write_gguf(D + "/m1.gguf", dirs(0));
    write_gguf(D + "/m2.gguf", dirs(1));
    write_text(D + "/m2.json", sidecar("add"));
    write_text(D + "/m1.json", sidecar("project", "\"combine\": {\"second_file\": \"m2.gguf\"}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/m1.gguf", "", H, LAYERS, ""), "mode mismatch");

    // layer ranges differ
    write_gguf(D + "/r1.gguf", dirs(0));        // layers 1..2
    write_gguf(D + "/r2.gguf", dirs(1, 2, 3));  // layers 2..3
    write_text(D + "/r2.json", sidecar("project"));
    write_text(D + "/r1.json", sidecar("project", "\"combine\": {\"second_file\": \"r2.gguf\"}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/r1.gguf", "", H, LAYERS, ""), "layer ranges differ");

    // second_file / second_scale validation
    write_gguf(D + "/s1.gguf", dirs(0));
    write_text(D + "/s1.json", sidecar("project", "\"combine\": {}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/s1.gguf", "", H, LAYERS, ""), "second_file missing");
    write_text(D + "/s1.json", sidecar("project", "\"combine\": 5"));
    EXPECT_THROWS(qsteer::steer_load(D + "/s1.gguf", "", H, LAYERS, ""), "'combine' must be an object");
    write_text(D + "/s1.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\", \"second_scale\": -1}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/s1.gguf", "", H, LAYERS, ""), "finite and >= 0");
    write_text(D + "/s1.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\", \"second_scale\": \"x\"}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/s1.gguf", "", H, LAYERS, ""), "must be a number");
    write_text(D + "/s1.json", sidecar("project", "\"combine\": {\"second_file\": \"<placeholder>.gguf\"}"));
    EXPECT_THROWS(qsteer::steer_load(D + "/s1.gguf", "", H, LAYERS, ""), "second_file missing");

    // ---- the orthogonality guard: a correlated pair still loads (warn, do not refuse) ----
    write_gguf(D + "/p1.gguf", dirs(0));
    write_gguf(D + "/p2.gguf", dirs(0)); // the same direction twice: cos = 1 per layer
    write_text(D + "/p2.json", sidecar("project"));
    write_text(D + "/p1.json", sidecar("project", "\"combine\": {\"second_file\": \"p2.gguf\"}"));
    int saved2 = dup(2);
    std::string cap = D + "/stderr.cap";
    int cfd = open(cap.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    dup2(cfd, 2);
    close(cfd);
    qsteer::SteerSpec par = qsteer::steer_load(D + "/p1.gguf", "", H, LAYERS, "");
    fflush(stderr);
    dup2(saved2, 2);
    close(saved2);
    EXPECT(!par.w2.empty()); // loaded anyway: the guard warns, it does not refuse
    EXPECT(qsteer::steer_combine_max_cos(par, LAYERS, H) > 0.99);
    FILE* cf = fopen(cap.c_str(), "rb");
    std::string capd;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, cf)) > 0) capd.append(buf, n);
    fclose(cf);
    EXPECT(capd.find("not orthogonal") != std::string::npos);

    // ---- steer_second_path: absolute stays, relative joins the sidecar's dir (both separators) ----
    EXPECT(qsteer::steer_second_path("/x/y/a.json", "b.gguf") == "/x/y/b.gguf");
    EXPECT(qsteer::steer_second_path("/x/y/a.json", "sub/dir/b.gguf") == "/x/y/sub/dir/b.gguf");
    EXPECT(qsteer::steer_second_path("/x/y/a.json", "/abs/b.gguf") == "/abs/b.gguf");
    EXPECT(qsteer::steer_second_path("/x/y/a.json", "C:\\w\\b.gguf") == "C:\\w\\b.gguf");
    EXPECT(qsteer::steer_second_path("a.json", "b.gguf") == "b.gguf");

    // ---- the QE_STEER_DIR claim-deferral ----
    unsetenv("QE_STEER");
    unsetenv("QE_STEER_META");
    unsetenv("QE_STEER_DEFAULT");
    // combiner loads: its second is dropped as combined; an unclaimed file stands alone
    const std::string E1 = tmpdir("sc_env1_");
    write_gguf(E1 + "/a.gguf", dirs(0));
    write_gguf(E1 + "/b.gguf", dirs(1));
    write_gguf(E1 + "/c.gguf", dirs(1));
    write_text(E1 + "/a.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\", \"name\": \"envcomb\"}"));
    write_text(E1 + "/b.json", sidecar("project"));
    write_text(E1 + "/c.json", sidecar("project"));
    setenv("QE_STEER_DIR", E1.c_str(), 1);
    int def = -2;
    std::vector<qsteer::SteerSpec> ev = qsteer::steer_load_env(H, LAYERS, "", &def);
    EXPECT(ev.size() == 2);
    bool saw_comb = false, saw_c = false, saw_drop = false;
    for (auto& x : ev) {
        if (x.name == "envcomb") { saw_comb = true; EXPECT(!x.w2.empty()); }
        if (x.name == "c") saw_c = true;
    }
    for (auto& d : qsteer::steer_dropped())
        if (d.second.find("combined into 'envcomb'") != std::string::npos) saw_drop = true;
    EXPECT(saw_comb && saw_c && saw_drop);
    EXPECT(def == -1); // no QE_STEER_DEFAULT: nothing is the default vector

    // a failed combiner releases its second: the second stands alone, the combiner is the only drop
    const std::string E2 = tmpdir("sc_env2_");
    write_text(E2 + "/a.gguf", "this is not a gguf");
    write_gguf(E2 + "/b.gguf", dirs(1));
    write_text(E2 + "/a.json", sidecar("project", "\"combine\": {\"second_file\": \"b.gguf\"}"));
    write_text(E2 + "/b.json", sidecar("project"));
    setenv("QE_STEER_DIR", E2.c_str(), 1);
    ev = qsteer::steer_load_env(H, LAYERS, "", &def);
    EXPECT(ev.size() == 1 && ev[0].name == "b");
    EXPECT(qsteer::steer_dropped().size() == 1);
    EXPECT(qsteer::steer_dropped()[0].first.find("a.gguf") != std::string::npos);

    // the A->B->C chain: A refuses (nesting), B loads carrying C, C is dropped as combined into B
    const std::string E3 = tmpdir("sc_env3_");
    write_gguf(E3 + "/ca.gguf", dirs(0));
    write_gguf(E3 + "/cb.gguf", dirs(1));
    write_gguf(E3 + "/cc.gguf", dirs(1));
    write_text(E3 + "/ca.json", sidecar("project", "\"combine\": {\"second_file\": \"cb.gguf\", \"name\": \"Acomb\"}"));
    write_text(E3 + "/cb.json", sidecar("project", "\"combine\": {\"second_file\": \"cc.gguf\", \"name\": \"Bcomb\"}"));
    write_text(E3 + "/cc.json", sidecar("project"));
    setenv("QE_STEER_DIR", E3.c_str(), 1);
    ev = qsteer::steer_load_env(H, LAYERS, "", &def);
    EXPECT(ev.size() == 1 && ev[0].name == "Bcomb" && !ev[0].w2.empty());
    int n_comb = 0, n_nested = 0;
    for (auto& d : qsteer::steer_dropped()) {
        if (d.second.find("combined into 'Bcomb'") != std::string::npos) n_comb++;
        if (d.second.find("nested combine refused") != std::string::npos) n_nested++;
    }
    EXPECT(n_comb == 1 && n_nested == 1);
    unsetenv("QE_STEER_DIR");

    if (fails) printf("steer_combine_unit: %d FAILURE(S)\n", fails);
    else printf("steer_combine_unit: all pass\n");
    return fails ? 1 : 0;
}