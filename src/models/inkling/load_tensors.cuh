// Inkling engine: safetensors file (one file, mmapped). Lines 91-166 of src/inkling/ink.cu before the split.
// Holds: Tens, File, env_on, __uint_as_float_h, __float_as_int_h, bf2f, e4m3_to_f.
// A piece of engine.cu, included there inside namespace ink; not a standalone header.
// ---------------------------------------------------------------- safetensors (one file, mmapped)
struct Tens {
    const uint8_t* p = nullptr;
    size_t n = 0;
    std::string dtype;
    std::vector<long long> shape;
};
struct File {
    std::map<std::string, Tens> t;
    void* map = nullptr;
    size_t size = 0;
    void open(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        ICHECK(fd >= 0, "cannot open %s", path.c_str());
        struct stat sb;
        ICHECK(fstat(fd, &sb) == 0, "fstat %s", path.c_str());
        size = sb.st_size;
        map = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        ICHECK(map != MAP_FAILED, "mmap %s", path.c_str());
        const uint8_t* b = (const uint8_t*)map;
        uint64_t hn;
        memcpy(&hn, b, 8);
        ICHECK(hn + 8 <= size, "bad header");
        Json h = Json::parse(std::string((const char*)b + 8, hn));
        const uint8_t* data = b + 8 + hn;
        for (auto& kv : h.obj) {
            if (kv.first == "__metadata__") continue;
            Tens x;
            x.dtype = kv.second["dtype"].str;
            for (auto& s : kv.second["shape"].arr) x.shape.push_back(s.i());
            long long o0 = kv.second["data_offsets"][0].i(), o1 = kv.second["data_offsets"][1].i();
            ICHECK(o0 >= 0 && o0 <= o1 && (uint64_t)o1 <= size - 8 - hn, "bad offsets %s", kv.first.c_str());
            x.p = data + o0;
            x.n = o1 - o0;
            t[kv.first] = x;
        }
    }
    const Tens& get(const std::string& k, const char* dt = nullptr, std::vector<long long> shape = {}) const {
        auto it = t.find(k);
        ICHECK(it != t.end(), "missing tensor %s", k.c_str());
        if (dt) ICHECK(it->second.dtype == dt, "%s: dtype %s, want %s", k.c_str(), it->second.dtype.c_str(), dt);
        if (!shape.empty()) ICHECK(it->second.shape == shape, "%s: unexpected shape", k.c_str());
        return it->second;
    }
};

static bool env_on(const char* k) {
    const char* v = getenv(k);
    return v && *v && *v != '0';
}
static float __uint_as_float_h(unsigned u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static int __float_as_int_h(float f) {
    int i;
    memcpy(&i, &f, 4);
    return i;
}
static float bf2f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float e4m3_to_f(uint8_t v) {
    int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float r;
    if (e == 15 && m == 7) r = NAN;
    else if (e == 0) r = ldexpf((float)m / 8.f, -6);
    else r = ldexpf(1.f + (float)m / 8.f, e - 7);
    return s ? -r : r;
}

