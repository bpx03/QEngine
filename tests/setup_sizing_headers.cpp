// The rules of the engines that need no CUDA, as a program that answers questions: tests/test_setup_sizing.py asks the same of tools/setup/sizing.py and compares.
// A line of the input is a name and numbers, a line of the output the answer. Build (the test does it), once with and once without -DQE_Q35=1:
//   g++ -std=c++20 -O1 -w -I src tests/setup_sizing_headers.cpp -o /tmp/ssh
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common/memory_budget.h"
#include "models/glimmer/exchange_cards.h"
#include "models/glimmer/kv_form.h"
#include "models/inkling/kv_form.h"
#include "models/mistral5/kv_form.h"
#include "models/mistral5/memory_one.h"
#include "models/mistral5/memory_start.h"
#include "models/qfn/exchange_pp_plan.h"

static double m5_grows(int rows) { return rows * 4. / 4 + 3. * 132 / 4 + 66; }
static int m5_row(double bits) { return m5::kv_form_find(std::to_string((int)bits).c_str())->kvb; }
static void gl_bits(double bits) { gl::kv_choose(std::to_string((int)bits).c_str(), gl::kv_set); }

int main() {
    for (std::string line; std::getline(std::cin, line);) {
        std::stringstream in(line);
        std::string what;
        in >> what;
        std::vector<double> v;
        for (double x; in >> x;) v.push_back(x);
        if (what == "ram") {   // total avail base fixed experts table arch_def pref_def arch_user kv_want kv_seats kv_one kv_tok needs_archive
            qe_hostbudget::In i;
            i.total = v[0], i.avail = v[1], i.base = v[2], i.fixed = v[3], i.experts = v[4], i.ngram = v[5], i.arch_def = v[6], i.pref_def = v[7], i.arch_user = v[8];
            i.qfn = v[5] > 0 || v[9] > 0, i.kv_want = v[9], i.kv_seats = v[10], i.kv_one = v[11], i.kv_tok = v[12], i.prefix_needs_archive = v[13] != 0;
            const qe_hostbudget::Out o = qe_hostbudget::plan(i);
            printf("%.0f %.0f %d %.0f\n", o.archive, o.prefix, (int)o.ngram_pinned, o.kv);
        } else if (what == "need") {   // cards seats context 4-bit fp16-state
            flash_pp::kv_layer_bytes() = v[3] ? 576. : 1040.;
            printf("%.0f %.0f %.0f\n", flash_pp::tp_fixed_need((int)v[0], (int)v[1], (long long)v[2], v[4] != 0), flash_pp::tp_fixed_real((int)v[0], (int)v[1], (long long)v[2]),
                   flash_pp::small_need((int)v[1], (long long)v[2], (long long)v[5], (int)v[0]));
        } else if (what == "fit") {   // context free cards seats
            flash_pp::kv_layer_bytes() = 1040.;
            printf("%lld\n", flash_pp::ctx_fit((long long)v[0], v[1], [&](long long c) { return flash_pp::tp_fixed_need((int)v[2], (int)v[3], c); }));
        } else if (what == "small") {   // cards total free context ram 4-bit
            flash_pp::kv_layer_bytes() = v[5] ? 576. : 1040.;
            const flash_pp::SmallPick p = flash_pp::small_vram_pick(true, true, (int)v[0], v[4] != 0, v[1], v[2], (long long)v[3], 0);
            printf("%d %d\n", (int)p.on, p.slots);
        } else if (what == "forms") {   // bits: a token of Inkling on one and two cards, a K/V row of Mistral 5, pages and host units of Glimmer's short-range layers
            const std::string b = std::to_string((int)v[0]);
            const ink::KvForm f = *ink::kv_form_find(b.c_str());
            gl_bits(v[0]);
            printf("%zu %zu %d %d %d %d\n", ink::kv_token_bytes(f, ink::NKV), ink::kv_token_bytes(f, ink::NKV / 2), (1 << 21) / f.cb, m5_row(v[0]), gl::kv_set.rings(), gl::host_units(gl::kv_set.win(), gl::WINDOW_LAYERS * gl::KV_HEADS));
        } else if (what == "cards") {   // slots, bits, then free and keep of every card
            std::vector<gl::Gpu> g;
            gl_bits(v[1]);
            for (size_t k = 2; k + 1 < v.size(); k += 2) g.push_back({(int)g.size(), true, 86, 82, v[k], v[k + 1]});
            const gl::Cards c = gl::choose_cards(g, (int)g.size(), (int)v[0]);
            for (int d : c.use) printf("%d ", d);
            printf("\n");
        } else if (what == "rows") {   // cards place free slots bits
            gl_bits(v[4]);
            printf("%.3f\n", std::min(1e17, gl::positions((int)v[0], (int)v[1], v[2], (int)v[3])));
        } else if (what == "four") {   // free fixed context bits
            const int kvb = m5_row(v[3]);
            const double page = 9. * (kvb + 132) / 4 * 4096, sb = 28 * 835584 / 4.;   // (start_parts: four pages of a state, two each where one is smaller than a quarter of it)
            m5::StartNeed n;
            n.free = v[0], n.fixed = v[1], n.row = 0.082 / 24, n.state = kvb == 528 ? 28 * 835584 / 1073741824. : 4 * page * std::ceil(sb / page) / 1073741824., n.kvb = kvb, n.cold = 18.25e6 / 1073741824., n.layers = 9, n.most = 512, n.grows = m5_grows, n.pool = [kvb](bool ram) { return 9. * (ram ? 136 : kvb + 132) / 4; };
            const m5::StartPlan p = m5::start_plan(n, m5::StartPlan{}, m5::StartSet{}, (int)v[2]);
            printf("%d %d %d %d %d %lld %d\n", (int)p.ram, p.rows, p.cache, p.cold, p.ctx, p.pool, (int)p.ok);
        } else if (what == "one") {   // free context conversations reserve original front later bits
            m5::OneAsk a;
            a.ctx = (long long)v[1], a.seqs = (int)v[2], a.rows = 32, a.spare = v[3], a.gdp8 = !v[4], a.shared = true, a.tensors = v[5], a.later = v[6], a.kvb = m5_row(v[7]);
            const m5::OnePlan p = m5::one_plan(v[0], a);
            printf("%.6f %d\n", p.bufs, p.slots);
        }
    }
}
