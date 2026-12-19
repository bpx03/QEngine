// gpt-oss engine: checkpoint index (safetensors shards, mmapped) and the card plan. Lines 85-249 of src/gptoss/gptoss.cu before the split.
// Holds: Tens, Files (shard index), make_plan.
// A piece of engine.cu, included there inside namespace gptoss; not a standalone header.
// ---------------------------------------------------------------- safetensors index (all shards, mmapped)
struct Tens {
    const uint8_t* p = nullptr;
    size_t n = 0;
    std::string dtype;
    std::vector<long long> shape;
};
struct Files {
    std::map<std::string, Tens> t;
    std::vector<std::pair<void*, size_t>> maps;
    static size_t skip_ws(const std::string& s, size_t i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) i++;
        return i;
    }
    static std::string str_at(const std::string& s, size_t& i) {   // s[i] == '"'
        std::string o;
        for (i++; i < s.size() && s[i] != '"'; i++) {
            if (s[i] == '\\' && i + 1 < s.size()) i++;
            o.push_back(s[i]);
        }
        i++;
        return o;
    }
    static size_t val_of(const std::string& o, const char* key) {
        const std::string k = std::string("\"") + key + "\"";
        size_t i = o.find(k);
        GCHECK(i != std::string::npos, "safetensors header: no %s", key);
        i = skip_ws(o, i + k.size());
        GCHECK(o[i] == ':', "safetensors header");
        return skip_ws(o, i + 1);
    }
    static std::vector<long long> ints_at(const std::string& o, size_t i) {
        std::vector<long long> v;
        GCHECK(o[i] == '[', "safetensors header");
        for (i++; i < o.size() && o[i] != ']';) {
            if (o[i] >= '0' && o[i] <= '9') {
                char* e = nullptr;
                v.push_back(strtoll(o.c_str() + i, &e, 10));
                i = e - o.c_str();
            } else
                i++;
        }
        return v;
    }
    size_t total_bytes() const {   // [gptoss-rel1-cards] the mapped files (the weights as stored)
        size_t b = 0;
        for (const auto& m : maps) b += m.second;
        return b;
    }
    void open_file(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        GCHECK(fd >= 0, "cannot open %s", path.c_str());
        struct stat sb;
        if (fstat(fd, &sb) != 0) {
            ::close(fd);
            GCHECK(false, "fstat %s", path.c_str());
        }
        void* m = sb.st_size ? mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        GCHECK(m != MAP_FAILED, "mmap %s", path.c_str());
        maps.push_back({m, (size_t)sb.st_size});
        const uint8_t* b = (const uint8_t*)m;
        uint64_t hn = 0;
        if (sb.st_size >= 8) memcpy(&hn, b, 8);
        GCHECK(sb.st_size >= 8 && hn <= (uint64_t)sb.st_size - 8, "bad header in %s", path.c_str());
        const std::string hdr((const char*)b + 8, hn);
        const uint8_t* data = b + 8 + hn;
        size_t i = skip_ws(hdr, 0);
        GCHECK(hdr[i] == '{', "safetensors header");
        i++;
        for (;;) {
            i = skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') break;
            if (hdr[i] == ',') {
                i++;
                continue;
            }
            GCHECK(hdr[i] == '"', "safetensors header key");
            const std::string name = str_at(hdr, i);
            i = skip_ws(hdr, i);
            GCHECK(hdr[i] == ':', "safetensors header");
            i = skip_ws(hdr, i + 1);
            GCHECK(hdr[i] == '{', "safetensors header value");
            size_t j = i;
            int depth = 0;
            for (; j < hdr.size(); j++) {
                if (hdr[j] == '"') {
                    str_at(hdr, j);
                    j--;
                } else if (hdr[j] == '{')
                    depth++;
                else if (hdr[j] == '}' && --depth == 0)
                    break;
            }
            const std::string obj = hdr.substr(i, j - i + 1);
            i = j + 1;
            if (name == "__metadata__") continue;
            Tens x;
            size_t d = val_of(obj, "dtype");
            x.dtype = str_at(obj, d);
            x.shape = ints_at(obj, val_of(obj, "shape"));
            const auto off = ints_at(obj, val_of(obj, "data_offsets"));
            GCHECK(off.size() == 2 && off[0] >= 0 && off[0] <= off[1] && (uint64_t)off[1] <= (uint64_t)sb.st_size - 8 - hn,
                   "bad offsets of %s", name.c_str());
            x.p = data + off[0];
            x.n = off[1] - off[0];
            GCHECK(!t.count(name), "duplicate tensor %s", name.c_str());
            t[name] = x;
        }
    }
    void open_dir(const std::string& dir) {
        std::vector<std::string> fs;
        std::error_code ec;
        GCHECK(std::filesystem::is_directory(dir, ec), "model directory %s not found", dir.c_str());
        for (auto& e : std::filesystem::directory_iterator(dir)) {
            const std::string f = e.path().filename().string();
            if (f.rfind("model-", 0) == 0 && f.size() > 12 && f.substr(f.size() - 12) == ".safetensors") fs.push_back(e.path().string());
        }
        std::sort(fs.begin(), fs.end());
        GCHECK(!fs.empty(), "no model-*.safetensors in %s", dir.c_str());
        for (auto& f : fs) open_file(f);
    }
    // shape: the expected dimensions (their product times the element size must be the byte count)
    const Tens& get(const std::string& name, const char* dtype, size_t bytes, std::initializer_list<long long> shape = {}) const {
        auto it = t.find(name);
        GCHECK(it != t.end(), "tensor %s missing", name.c_str());
        if (shape.size()) GCHECK(it->second.shape == std::vector<long long>(shape), "tensor %s: unexpected shape", name.c_str());
        GCHECK(it->second.dtype == dtype && it->second.n == bytes, "tensor %s: %s %zu bytes, expected %s %zu", name.c_str(),
               it->second.dtype.c_str(), it->second.n, dtype, bytes);
        return it->second;
    }
    ~Files() {
        for (auto& m : maps) munmap(m.first, m.second);
    }
};

// ---------------------------------------------------------------- planner
Plan make_plan(const std::vector<int>& devices, const std::vector<long long>& free_mb) {
    Plan p;
    p.ngpu = (int)devices.size();
    GCHECK(p.ngpu >= 1 && p.ngpu <= 4, "1..4 cards, got %d", p.ngpu);
    const int n = p.ngpu;
    // KV heads: 8 / n each, the remainder to the cards with the most free memory (ties: lower rank)
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return free_mb[a] > free_mb[b]; });
    int kvn[4] = {};
    for (int i = 0; i < n; i++) kvn[i] = NKV / n;
    for (int i = 0; i < NKV % n; i++) kvn[order[i]]++;
    int kv = 0, jb = 0, v = 0;
    for (int i = 0; i < n; i++) {
        p.dev[i] = devices[i];
        p.kv0[i] = kv;
        p.kvn[i] = kvn[i];
        kv += kvn[i];
        p.jb0[i] = jb;
        p.jbn[i] = NBLK / n + (i < NBLK % n ? 1 : 0);
        jb += p.jbn[i];
        p.v0[i] = v;
        p.vn[i] = VOCAB / n + (i < VOCAB % n ? 1 : 0);
        v += p.vn[i];
    }
    return p;
}

