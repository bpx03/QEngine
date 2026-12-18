#pragma once
// [dsv4-1214-vision] QEngine-side adapter for the vision tower (ds4_vision.cu = Maya v1.2.22 upstream).
// The tower's only input outside the kernels is its Reader callback (ds4_vision.cuh): name -> (shape, BF16 bytes).
// DeepSeek-V4.1-Flash-1214 ships the tower as a flat BF16 blob (vision.bin) indexed by vision.json
// ({"from": ..., "config": {vision.num_hidden_layers: 32, ...}, "tensors": [[name, dtype, offset, nbytes, [dims]], ...]},
// dims in PyTorch order = what the tower's load() checks against; the three marker rows image_start / image_newline /
// image_end live here too).  This file maps that pair onto the tower's Reader; nothing else about the tower changes.
// The tower is Maya v1.2.22 upstream (namespace maya::ds4); this QEngine adapter stays in strata::ds4 and
// qualifies the tower's Reader type. The callback contract is unchanged, so the adapter's logic is untouched.
#include "ds4_vision.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

namespace strata::ds4 {

// ---------------------------------------------------------------- a minimal JSON reader (vision.json only)
// Recursive descent over the whole document: objects, arrays, strings, numbers, true / false / null.  vision.json is
// machine generated and small; this parses it verbatim, no dependencies.  On a syntax error the parse stops and the
// caller reports it (parse() returns false).
namespace visjson {

struct Value;
using ValuePtr = Value*;

struct Value {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;   // order kept (vision.json's tensors are positional anyway)

    const Value* find(const std::string& key) const {
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    double as_num(double def) const { return kind == kNum ? num : def; }
};

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s), i_(0) {}
    bool parse(Value* out) {
        skip_ws();
        if (!value(out)) return false;
        skip_ws();
        return i_ == s_.size();   // (trailing junk is an error)
    }

private:
    const std::string& s_;
    size_t i_;

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (s_.compare(i_, n, w) != 0) return false;
        i_ += n;
        return true;
    }
    bool value(Value* v) {
        skip_ws();
        if (i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '{') return object(v);
        if (c == '[') return array(v);
        if (c == '"') {
            v->kind = Value::kStr;
            return string(&v->str);
        }
        if (c == 't' || c == 'f') {
            v->kind = Value::kBool;
            if (lit("true")) { v->b = true; return true; }
            i_ -= 4;
            if (lit("false")) return true;
            return false;
        }
        if (c == 'n') {
            v->kind = Value::kNull;
            return lit("null");
        }
        return number(v);
    }
    bool number(Value* v) {
        const size_t b = i_;
        if (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+')) ++i_;
        bool any = false;
        while (i_ < s_.size() && ((s_[i_] >= '0' && s_[i_] <= '9') || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' ||
                                  s_[i_] == '-' || s_[i_] == '+')) {
            if (s_[i_] >= '0' && s_[i_] <= '9') any = true;
            ++i_;
        }
        if (!any) { i_ = b; return false; }
        v->kind = Value::kNum;
        v->num = std::strtod(s_.substr(b, i_ - b).c_str(), nullptr);
        return true;
    }
    bool string(std::string* out) {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out->clear();
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                const char e = s_[i_++];
                switch (e) {
                    case '"': out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/': out->push_back('/'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    case 'u': {   // (vision.json is ASCII; a \u escape would be a surprise: kept literal)
                        if (i_ + 4 > s_.size()) return false;
                        out->append(s_, i_ - 2, 6);
                        i_ += 4;
                        break;
                    }
                    default: return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }
    bool array(Value* v) {
        v->kind = Value::kArr;
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        for (;;) {
            v->arr.emplace_back();
            if (!value(&v->arr.back())) return false;
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ',') { ++i_; continue; }
            if (s_[i_] == ']') { ++i_; return true; }
            return false;
        }
    }
    bool object(Value* v) {
        v->kind = Value::kObj;
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        for (;;) {
            skip_ws();
            std::string k;
            if (!string(&k)) return false;
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            v->obj.emplace_back(std::move(k), Value());
            if (!value(&v->obj.back().second)) return false;
            skip_ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ',') { ++i_; continue; }
            if (s_[i_] == '}') { ++i_; return true; }
            return false;
        }
    }
};

}  // namespace visjson

// ---------------------------------------------------------------- the store
struct VisTensor {
    std::string name, dtype;
    uint64_t offset = 0, nbytes = 0;
    std::vector<int64_t> shape;   // PyTorch order ([out, in] for the weights), as the tower's load() checks
};

// vision.bin + vision.json in one directory, mapped read-only.  reader() hands the tower its Reader callback; the
// callback follows the tower's contract exactly: fill shape, and (dst set) the tensor's BF16 bytes into dst.  A
// checkpoint that stored an F32 tensor is rounded to BF16 here the same way the strata engine rounds it (nearest
// even), so the tower always sees the bits it was written for.
class VisionStore {
public:
    VisionStore() = default;   // (the deleted copy below would otherwise suppress the implicit one)
    ~VisionStore() { close(); }
    VisionStore(const VisionStore&) = delete;
    VisionStore& operator=(const VisionStore&) = delete;

    bool open(const std::string& dir, std::string& err) {
        close();
        // the index
        const std::string jp = dir + "/vision.json";
        std::FILE* f = std::fopen(jp.c_str(), "rb");
        if (f == nullptr) {
            err = "vision store: cannot open " + jp;
            return false;
        }
        std::string js;
        char buf[1 << 16];
        size_t got;
        while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) js.append(buf, got);
        std::fclose(f);
        visjson::Value root;
        visjson::Parser p(js);
        if (!p.parse(&root)) {
            err = "vision store: " + jp + " is not parseable JSON";
            return false;
        }
        const visjson::Value* cfg = root.find("config");
        if (cfg == nullptr || cfg->kind != visjson::Value::kObj) {
            err = "vision store: " + jp + " has no config object";
            return false;
        }
        for (const auto& kv : cfg->obj) cfg_.insert(kv);
        const visjson::Value* ts = root.find("tensors");
        if (ts == nullptr || ts->kind != visjson::Value::kArr) {
            err = "vision store: " + jp + " has no tensors array";
            return false;
        }
        for (const visjson::Value& t : ts->arr) {
            if (t.kind != visjson::Value::kArr || t.arr.size() < 5) continue;
            const visjson::Value& e = t.arr[0], &dt = t.arr[1], &off = t.arr[2], &nb = t.arr[3], &sh = t.arr[4];
            if (e.kind != visjson::Value::kStr) continue;
            VisTensor x;
            x.name = e.str;
            x.dtype = dt.kind == visjson::Value::kStr ? dt.str : std::string();
            x.offset = (uint64_t) off.as_num(0);
            x.nbytes = (uint64_t) nb.as_num(0);
            if (sh.kind == visjson::Value::kArr)
                for (const visjson::Value& d : sh.arr) x.shape.push_back((int64_t) d.as_num(0));
            t_.emplace(x.name, std::move(x));
        }
        if (t_.empty()) {
            err = "vision store: " + jp + " lists no tensors";
            return false;
        }
        // the blob
        const std::string bp = dir + "/vision.bin";
        const int fd = ::open(bp.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "vision store: cannot open " + bp;
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            err = "vision store: " + bp + " is not a regular file";
            return false;
        }
        void* m = MAP_FAILED;
        if (st.st_size > 0) m = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            ::close(fd);
            err = "vision store: mapping " + bp + " failed";
            return false;
        }
        base_ = (const uint8_t*) m;
        size_ = (size_t) st.st_size;
        fd_ = fd;
        return true;
    }
    void close() {
        if (base_ != nullptr) ::munmap((void*) base_, size_);
        if (fd_ >= 0) ::close(fd_);
        base_ = nullptr;
        size_ = 0;
        fd_ = -1;
        t_.clear();
        cfg_.clear();
    }

    const VisTensor* find(const std::string& name) const {
        auto it = t_.find(name);
        return it == t_.end() ? nullptr : &it->second;
    }
    // a config number (vision.num_hidden_layers, ...) or def when absent
    double cfg_num(const std::string& key, double def) const {
        auto it = cfg_.find(key);
        return it == cfg_.end() ? def : it->second.as_num(def);
    }
    bool cfg_has(const std::string& key) const { return cfg_.count(key) != 0; }

    // one tensor's bytes as BF16 into dst (an F32 tensor is rounded, as in reader()); false when absent or outside the blob
    bool read_bf16(const std::string& name, void* dst) const {
        const VisTensor* t = find(name);
        if (t == nullptr || t->offset + t->nbytes > size_) return false;
        const uint8_t* src = base_ + t->offset;
        if (t->dtype == "BF16") {
            if (t->nbytes % 2 != 0) return false;
            std::memcpy(dst, src, (size_t) t->nbytes);
            return true;
        }
        if (t->dtype == "F32") {
            const size_t n = t->nbytes / 4;
            uint16_t* o = (uint16_t*) dst;
            for (size_t i = 0; i < n; ++i) {
                uint32_t u;
                std::memcpy(&u, src + i * 4, 4);
                o[i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            return true;
        }
        return false;
    }

    // the tower's Reader: (name, shape, dst) -> false when the tensor is not there; shape filled either way; dst (when
    // set) gets the tensor's bytes as BF16 (an F32 tensor is rounded to nearest even, as the strata engine's).
    maya::ds4::VisionTower::Reader reader() const {
        const VisionStore* self = this;
        return [self](const std::string& name, std::vector<int64_t>& shape, void* dst) -> bool {
            const VisTensor* t = self->find(name);
            if (t == nullptr) return false;
            shape = t->shape;
            if (dst == nullptr) return true;
            if (t->offset + t->nbytes > self->size_) return false;   // (a truncated blob: never read past it)
            const uint8_t* src = self->base_ + t->offset;
            if (t->dtype == "BF16") {
                if (t->nbytes % 2 != 0) return false;
                std::memcpy(dst, src, (size_t) t->nbytes);
                return true;
            }
            if (t->dtype == "F32") {   // the strata engine's rounding (its read_bf16), bit for bit
                const size_t n = t->nbytes / 4;
                uint16_t* o = (uint16_t*) dst;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u;
                    std::memcpy(&u, src + i * 4, 4);
                    o[i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
                return true;
            }
            return false;   // (the tower's weights are BF16; anything else is refused, not guessed)
        };
    }

private:
    std::map<std::string, VisTensor> t_;
    std::map<std::string, visjson::Value> cfg_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
};

}  // namespace strata::ds4