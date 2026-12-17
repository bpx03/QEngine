// The planning rules with the QE_Q35 dims (16 q / 32 value / 16 key heads, 256+1 experts x 4 groups), linked
// against plan.cu compiled -DQE_Q35 (its own target: the dims are constexpr in flash.h, the two configs cannot
// share a translation unit). Exists because make_plan / plan_groups moved to plan.cu and a target that forgets
// that file loses them silently - and because the TP6 asserts that hold for Flash-Next (24 / 48 divide by 6)
// are false for q35, where ranks 3 / 5 / 6 split through the generic ranges instead. No CUDA call: a ctest entry
// that passes without a GPU, like flash_tp5_plan_unit.
#include "flash/flash.h"
#include "flash/pp_plan.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#define require(ok, why) do { if (!(ok)) { std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,why); throw std::runtime_error(why); } } while (0)
using namespace flash;
int main() {
    try {
#ifdef QE_Q35
        require(NQ == 16 && LNV == 32 && LNK == 16,"flash_q35_plan_unit must be compiled -DQE_Q35");
#else
        require(false,"flash_q35_plan_unit was built without QE_Q35");
#endif
        static_assert(NGRP == 4 && NE == 256,"q35 expert geometry");
        for(int n=1;n<=6;++n) {
            const auto plans=make_plan(n,std::vector<double>(n,1.0));
            std::vector<int> qs(NQ),vs(LNV),voc(VOCAB),groups((NE+1)*NGRP);
            int tot=0;
            for(int r=0;r<n;++r) {
                const Plan& p=plans[r];
                require(p.q0==q_begin(r,n) && p.q1==q_end(r,n),"Q plan/helpers disagree");
                require(p.v0==v_begin(r,n) && p.v1==v_end(r,n),"V plan/helpers disagree");
                require(p.k0==k_begin(r,n) && p.k1==k_end(r,n),"K plan/helpers disagree");
                require(p.q1-p.q0>=1 && p.q1-p.q0<=q_capacity(n),"q range empty or past the padded capacity");
                require(p.k1-p.k0>=1 && p.k1-p.k0<=LNK,"key head range empty or past the key heads");
                if(n==2 || n==4) require(p.q1-p.q0==NQ/n && p.v1-p.v0==LNV/n,"q35 2/4-rank even split changed");
                if(n==3) require(p.q1-p.q0==(r<2?5:6),"[q35-tp3] q split 5 / 5 / 6 changed");
                for(int h=p.q0;h<p.q1;++h) { ++qs[h]; require(q_owner(h,n)==r,"Q owner inverse"); }
                for(int h=p.v0;h<p.v1;++h) { ++vs[h]; require(h/(LNV/LNK)>=p.k0 && h/(LNV/LNK)<p.k1,"value maps outside local keys"); }
                for(int word=p.voc0;word<p.voc1;++word) ++voc[word];
                for(size_t g=0;g<groups.size();++g) if(p.gcard[g]==r) ++groups[g];
                tot+=plan_groups(p);
            }
            for(int count:qs) require(count==1,"Q split gap/overlap");
            for(int count:vs) require(count==1,"V split gap/overlap");
            for(int count:groups) require(count==1,"expert split gap/overlap");
            for(int count:voc) require(count==1,"vocab split gap/overlap");
            require(tot==(NE+1)*NGRP,"expert groups lost across ranks");
        }
        for(int n:{0,7}) { bool rejected=false; try { make_plan(n,std::vector<double>(n,1)); } catch(const std::runtime_error&) { rejected=true; } require(rejected,"invalid TP count accepted"); }
        std::printf("flash_q35_plan_unit: q35 planning rules passed with no CUDA call\n");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"flash_q35_plan_unit: %s\n",e.what()); return 1; }
}
