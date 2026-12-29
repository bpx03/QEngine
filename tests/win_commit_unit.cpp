// How much commit Windows can still give (src/compat/win/qe_win_commit.h), on the numbers of tests/win_commit_cases.txt: 16, 32 and 64 GB of RAM with a managed, a fixed and no
// pagefile, a disk with little space, a job's limit; and which registry entries mean "managed". The launcher's copy of the rule: launcher_check.ps1. No GPU, any system:
//   g++ -std=c++20 -O1 -o /tmp/wc tests/win_commit_unit.cpp && /tmp/wc tests/win_commit_cases.txt
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "../src/compat/win/qe_win_commit.h"

int main(int ac, char** av) {
    std::ifstream f(ac > 1 ? av[1] : "tests/win_commit_cases.txt");
    int n = 0, bad = 0;
    for (std::string l; std::getline(f, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        std::istringstream s(l);
        std::string kind;
        if (!(s >> kind) || kind[0] == '#') continue;
        bool ok = false;
        std::ostringstream got;
        if (kind == "left") {
            std::string name, how, job;
            double ram = 0, avail = 0, size = 0, total = 0, free = 0, want = -1;
            s >> name >> ram >> avail >> how >> size >> total >> free >> job >> want;
            const double grows = how == "managed" ? qe_pagefile_growth(ram * QE_GIB, size * QE_GIB, total * QE_GIB, free * QE_GIB) : 0.;
            const double left = qe_commit_left(avail * QE_GIB, grows, job == "-" ? -1. : std::stod(job) * QE_GIB) / QE_GIB;
            ok = !s.fail() && std::abs(left - want) < 1e-6, got << left;
        } else if (kind == "managed") {
            std::string drive, want, list;
            s >> drive >> want >> std::ws;
            std::getline(s, list);
            for (char& c : list) if (c == ';') c = 0;
            list += '\0';                                    // (and the string's own end: the empty entry)
            const bool m = qe_pagefile_managed(list.c_str(), drive[0]);
            ok = m == (want == "yes"), got << (m ? "yes" : "no");
        }
        n++, bad += !ok;
        std::cout << (ok ? "ok    " : "FAIL  ") << l << (ok ? "" : "   got " + got.str()) << "\n";
    }
    std::cout << (bad || n < 25 ? "FAILED: " : "all passed: ") << n - bad << " of " << n << "\n";
    return bad || n < 25;
}
