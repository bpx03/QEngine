#define QE_FLASH_DEV_TU
#include "models/qfn_w8/engine.h"
#include "models/qfn_w8/kernels.cuh"
#include "models/qfn_w8/kernels/prefill_quant.cuh"
#include "models/qfn_w8/w8_repack.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace flash;
static int fails = 0;
#define require(ok, why) \
    do { if (!(ok)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (why)); throw std::runtime_error(why); } } while (0)
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { CUDA_CHECK(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Pinned {
    uint8_t* p = nullptr;
    explicit Pinned(size_t n) { CUDA_CHECK(cudaHostAlloc((void**)&p, n, cudaHostAllocPortable)); }
    ~Pinned() { if (p) CUDA_CHECK(cudaFreeHost(p)); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
static uint16_t bits(bf16 x) { uint16_t v; std::memcpy(&v, &x, 2); return v; }
static void compare(const std::vector<float>& actual, const std::vector<float>& expected, double tolerance) {
    double error = 0, norm = 0;
    require(actual.size() == expected.size(), "output extent");
    if (actual.size() != expected.size()) return;
    bool nonfinite = false;
    for (size_t i = 0; i < actual.size(); ++i) {
        nonfinite = nonfinite || !std::isfinite(actual[i]);
        const double d = actual[i] - expected[i]; error += d*d; norm += double(expected[i])*expected[i];
    }
    require(!nonfinite, "nonfinite output");
    const double relative = std::sqrt(error / std::max(norm, 1e-30));
    if (relative > tolerance) { std::fprintf(stderr,"FAIL normalized RMS %.9g exceeds %.9g\n",relative,tolerance); ++fails; }
}
// Compare through lane/register coordinates, independent of repack's row-major traversal.
static void check_packed_mapping(const uint8_t* packed, const bf16* packed_s, int n, int k,
                                 const std::vector<uint8_t>& source, const std::vector<bf16>& scales) {
    for (int tile=0;tile<n/16;++tile) for (int chunk=0;chunk<k/32;++chunk) for (int lane=0;lane<32;++lane)
        for (int step=0;step<2;++step) for (int half=0;half<2;++half) for (int high=0;high<2;++high) for (int odd=0;odd<2;++odd) {
            const int row=tile*16+lane/4+high*8, col=chunk*32+step*16+half*8+(lane%4)*2+odd;
            const size_t p=(((size_t(tile)*(k/32)+chunk)*32+lane)*16)+step*8+(half*2+high)*2+odd;
            require(packed[p]==uint8_t(source[size_t(row)*k+col]^0x80),"INT8 code bits changed");
        }
    for(int r=0;r<n;++r) for(int g=0;g<k/128;++g)
        require(bits(packed_s[(size_t(r/16)*(k/128)+g)*16+r%16])==bits(scales[size_t(r)*(k/128)+g]),"BF16 scale bits changed");
}
static void packing_case(int n, int k, std::vector<uint8_t> source={},std::vector<bf16> scales={}) {
    if(source.empty()) {
        source.resize(size_t(n)*k);
        for (int r=0;r<n;++r) for(int c=0;c<k;++c) {
            int q=((r*31+c*17)%255)-127;
            if ((r+c)%13==0) q=0;
            if ((r+c)%29==0) q=127;
            if ((r+c)%31==0) q=-127;
            if ((r==0 && c<128) || r==n-1) q=0;
            source[size_t(r)*k+c]=uint8_t(q+128);
        }
    }
    if(scales.empty()) {
        scales.resize(size_t(n)*(k/128));
        for(size_t i=0;i<scales.size();++i) scales[i]=__float2bfloat16((i%7==0)?1.f:float(i%11+1)/128.f);
        for(int group=0;group<k/128;++group) scales[size_t(n-1)*(k/128)+group]=__float2bfloat16(1.f);
    }
    require(source.size()==size_t(n)*k && scales.size()==size_t(n)*(k/128),"packing input extent");
    Device<uint8_t> src(source.size()), dst(source.size()); Device<bf16> ss(scales.size()), ds(scales.size());
    CUDA_CHECK(cudaMemcpy(src.p,source.data(),source.size(),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ss.p,scales.data(),scales.size()*2,cudaMemcpyHostToDevice));
    repack_w8(reinterpret_cast<int32_t*>(src.p),ss.p,n,k,reinterpret_cast<uint4*>(dst.p),ds.p,0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> packed(source.size()); std::vector<bf16> packed_s(scales.size());
    CUDA_CHECK(cudaMemcpy(packed.data(),dst.p,packed.size(),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(packed_s.data(),ds.p,packed_s.size()*2,cudaMemcpyDeviceToHost));
    check_packed_mapping(packed.data(),packed_s.data(),n,k,source,scales);
    W8 w{reinterpret_cast<uint4*>(dst.p),ds.p,n,k};
    for(int m : {1,2,3,8,9,16,17,32,33,64,65}) {
        const int ldx=k+16, ldy=n+16;
        std::vector<bf16> x(size_t(m)*ldx);
        for(int t=0;t<m;++t) for(int c=0;c<k;++c) x[size_t(t)*ldx+c]=__float2bfloat16(float((t*7+c*3)%31-15)/32.f);
        Device<bf16> dx(x.size()); Device<float> dy(size_t(m)*ldy);
        CUDA_CHECK(cudaMemcpy(dx.p,x.data(),x.size()*2,cudaMemcpyHostToDevice));
        for (int off=0;off<m;off+=kMaxBatchRows)
            gemv_w8(w,dx.p+size_t(off)*ldx,ldx,dy.p+size_t(off)*ldy,ldy,std::min(m-off,kMaxBatchRows),0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> y(size_t(m)*ldy), actual, expected;
        CUDA_CHECK(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost));
        for(int t=0;t<m;++t) for(int r=0;r<n;++r) {
            double v=0;
            for(int c=0;c<k;++c) v+=float(int(source[size_t(r)*k+c])-128)*__bfloat162float(scales[size_t(r)*(k/128)+c/128])*__bfloat162float(x[size_t(t)*ldx+c]);
            actual.push_back(y[size_t(t)*ldy+r]); expected.push_back(float(v));
        }
        compare(actual,expected,1e-4);
        // Production R8 quantizer launches whole warps; small tiles above still exercise lossless repack/GEMV.
        if (k % 512 != 0) continue;
        Device<int8_t> xq(size_t(m)*k); Device<float2> xs(size_t(m)*(k/128));
        k_x_to_r8<<<m,k/16>>>(dx.p,ldx,k,xq.p,xs.p);
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_q,cudaFuncAttributeMaxDynamicSharedMemorySize,RQ_SMEM));
        k_rows_q<<<dim3((m+RQ_TB-1)/RQ_TB,(n+RQ_NB-1)/RQ_NB),256,RQ_SMEM>>>(
            w.q,w.s,k,n,xq.p,xs.p,dy.p,ldy,m);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost));
        actual.clear(); expected.clear();
        for(int t=0;t<m;++t) for(int r=0;r<n;++r) {
            double v=0;
            for(int group=0;group<k/128;++group) {
                float mx=0;
                for(int c=group*128;c<(group+1)*128;++c)
                    mx=std::max(mx,std::fabs(__bfloat162float(x[size_t(t)*ldx+c])));
                float scale=mx>0?mx/127.f:1.f;
                uint32_t raw; std::memcpy(&raw,&scale,4); raw&=~3u; std::memcpy(&scale,&raw,4);
                int dot=0;
                for(int c=group*128;c<(group+1)*128;++c) {
                    const int q=int(std::nearbyint(__bfloat162float(x[size_t(t)*ldx+c])/scale));
                    dot+=(int(source[size_t(r)*k+c])-128)*q;
                }
                v+=dot*double(scale)*__bfloat162float(scales[size_t(r)*(k/128)+group]);
            }
            actual.push_back(y[size_t(t)*ldy+r]); expected.push_back(float(v));
        }
        compare(actual,expected,1e-4);
    }
}
static int host_xh_pos(int column) {
    const int chunk=column/64, c=column%64;
    return chunk*64+(c&1)+((c/8)%2)*2+((c/16)%2)*4+(c/32)*8+((c/2)%4)*16;
}
static float xh_round(float value) {
    return __half2float(__float2half_rn(std::clamp(value,-2047.f,2047.f)/16.f))*16.f;
}
template<int Bits> struct GroupFixture {
    std::vector<int> gate, down;
    std::vector<char> packed;
    static float scale_at(int row,int group) {  // distinct per (row, group), exact in both bf16 and fp16 scales
        return (Bits==8?1.f/8192.f:1.f/512.f)*(1.f+((row*5+group*3)%4)/16.f);
    }
    GroupFixture() : gate(size_t(2*GRP)*H),down(size_t(H)*GRP),packed(ExpertLayout<Bits>::bytes) {
        const int bound=Bits==8?127:7;
        for(size_t i=0;i<gate.size();++i) gate[i]=int((i*17+i/H*11)%(2*bound+1))-bound;
        for(size_t i=0;i<down.size();++i) down[i]=int((i*13+i/GRP*3)%(2*bound+1))-bound;
        for(int c=0;c<H;++c) { gate[c]=bound; gate[size_t(8)*H+c]=bound; }
        for(int c=0;c<GRP;++c) down[c]=bound;
        pack(gate,2*GRP,H,0,ExpertLayout<Bits>::gs);
        pack(down,H,GRP,ExpertLayout<Bits>::dq,ExpertLayout<Bits>::ds);
    }
    void pack(const std::vector<int>& values,int n,int k,size_t qo,size_t so) {
        std::vector<uint8_t> source(size_t(n)*k*Bits/8,0);
        if constexpr(Bits==8) {
            for(size_t i=0;i<values.size();++i) source[i]=uint8_t(values[i]+128);
        } else {
            for(size_t i=0;i<values.size();++i) source[i/2]|=uint8_t(values[i]+8)<<((i%2)*4);
        }
        std::vector<bf16> scales(size_t(n)*(k/128));
        for (int row=0;row<n;++row) for (int group=0;group<k/128;++group) scales[size_t(row)*(k/128)+group]=__float2bfloat16(scale_at(row,group));
        Device<uint8_t> src(source.size()),q(source.size()); Device<bf16> ss(scales.size()),s(scales.size());
        CUDA_CHECK(cudaMemcpy(src.p,source.data(),source.size(),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ss.p,scales.data(),scales.size()*2,cudaMemcpyHostToDevice));
        if constexpr(Bits==8) repack_w8(reinterpret_cast<int32_t*>(src.p),ss.p,n,k,reinterpret_cast<uint4*>(q.p),s.p,0);
        else repack_w4(reinterpret_cast<int32_t*>(src.p),ss.p,n,k,reinterpret_cast<uint4*>(q.p),s.p,0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(packed.data()+qo,q.p,source.size(),cudaMemcpyDeviceToHost));
        if constexpr(Bits==8) CUDA_CHECK(cudaMemcpy(packed.data()+so,s.p,scales.size()*2,cudaMemcpyDeviceToHost));
        else {
            std::vector<__half> hs(scales.size());  // scales live in the slot layout repack_scales_kernel writes
            for (int row=0;row<n;++row) for (int group=0;group<k/128;++group)
                hs[size_t((row/16)*(k/128)+group)*16+row%16]=__float2half_rn(scale_at(row,group));
            std::memcpy(packed.data()+so,hs.data(),hs.size()*2);
        }
    }
};
template<int Bits,int NT> static void decode_launch(const MoeJob* jobs,const int* count,const float* weights,
                                                    const __half* x,__half* act,float* y,int m) {
    if constexpr (Bits == 4) { k_moe_gu<NT><<<dim3(16,2),128>>>(jobs,count,weights,x,act,m); k_moe_dn<NT><<<H/16,256>>>(jobs,count,act,y,m); }
    else { k_moe_gu_w8<8,NT><<<dim3(16,2),128>>>(jobs,count,weights,x,act,m); k_moe_dn_w8<8,NT><<<H/16,256>>>(jobs,count,act,y,m); }
}
template<int Bits> static void decode_rows(const MoeJob* jobs,const int* count,const float* weights,
                                           const __half* x,__half* act,float* y,int m) {
    if(m<=8) decode_launch<Bits,1>(jobs,count,weights,x,act,y,m);
    else if(m<=16) decode_launch<Bits,2>(jobs,count,weights,x,act,y,m);
    else if(m<=24) decode_launch<Bits,3>(jobs,count,weights,x,act,y,m);
    else decode_launch<Bits,4>(jobs,count,weights,x,act,y,m);
}
template<int Bits> static void expert_case() {
    g_grp_bytes = ExpertLayout<Bits>::bytes;
    CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(g_grp_bytes)));
    GroupFixture<Bits> group;
    const size_t bytes=2*group.packed.size();
    Device<char> resident(bytes),cache(bytes),stage(bytes);
    char *host=nullptr,*mapped=nullptr;
    CUDA_CHECK(cudaHostAlloc(&host,bytes,cudaHostAllocMapped));
    std::memcpy(host,group.packed.data(),group.packed.size());
    std::memcpy(host+group.packed.size(),group.packed.data(),group.packed.size());
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped,host,0));
    CUDA_CHECK(cudaMemcpy(resident.p,host,bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.p,host,bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(stage.p,cache.p,bytes,cudaMemcpyDeviceToDevice));
    Device<MoeJob> jobs(2); Device<int> count(1); const int nj=2;
    CUDA_CHECK(cudaMemcpy(count.p,&nj,4,cudaMemcpyHostToDevice));
    Device<__half> x(size_t(MAXM)*H),act(size_t(2)*MAXM*GRP); Device<float> y(size_t(MAXM)*H),jw(2*MAXM);
    Device<int> jrow(2*(MAXM+1)); Device<float> grouped_weights(2*MAXM);
    Device<int> map((NE+1)*NGRP),selection(MAXM*TOPK);
    Device<float> route_weight(MAXM*TOPK),shared_weight(MAXM);
    Device<uintptr_t> cold_ptr(2); Device<unsigned char> touch(2); Device<unsigned> cold_count(1);
    std::vector<int> host_map((NE+1)*NGRP,-1);
    host_map[0]=0; host_map[NE*NGRP]=1;
    CUDA_CHECK(cudaMemcpy(map.p,host_map.data(),host_map.size()*4,cudaMemcpyHostToDevice));
    std::vector<bf16> router(size_t(528)*H),router_input(size_t(MAXM)*H);
    std::vector<float> actual_logits(528,0);
    for(int e=0;e<=NE;++e) {
        const float logit=e==NE?-127.f/128.f:(e==0?0.f:(e<TOPK?-127.f/32.f:-127.f));
        router[size_t(e)*H]=__float2bfloat16(logit);
        const float value=__bfloat162float(router[size_t(e)*H]);
        const float scale=__bfloat162float(__float2bfloat16(std::fabs(value)/127.f));
        actual_logits[e]=scale>0?float(std::clamp(int(std::nearbyint(value/scale)),-127,127))*scale:0.f;
    }
    for(int t=0;t<MAXM;++t) router_input[size_t(t)*H]=__float2bfloat16(1.f);
    double normalization=0;
    for(int e=0;e<NE;++e) normalization+=std::exp(double(actual_logits[e])-actual_logits[0]);
    const float routed=1.f/float(normalization),shared=1.f/(1.f+std::exp(-actual_logits[NE]));
    Device<bf16> rw(router.size()),rx(router_input.size()),rs(size_t(528)*(H/128));
    Device<uint4> rq(size_t(528)*H/16),r16(size_t(528)*H/8);
    Device<float> logits(size_t(MAXM)*528),fused_part(size_t(RF_SPLIT)*RF_TILES*32*4);
    Device<unsigned> route_counter(1);
    CUDA_CHECK(cudaMemcpy(rw.p,router.data(),router.size()*2,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rx.p,router_input.data(),router_input.size()*2,cudaMemcpyHostToDevice));
    quantize_w8(rw.p,528,H,rq.p,rs.p,0);
    repack_w16(rw.p,528,H,r16.p,0);
    std::vector<float> all_logits(size_t(MAXM)*528);
    for(int t=0;t<MAXM;++t) std::copy(actual_logits.begin(),actual_logits.end(),all_logits.begin()+size_t(t)*528);
    CUDA_CHECK(cudaMemcpy(logits.p,all_logits.data(),all_logits.size()*4,cudaMemcpyHostToDevice));
    int one_warp=0; CUDA_CHECK(cudaMemcpyFromSymbol(&one_warp,g_moe_dn_1w,sizeof(one_warp)));
    std::vector<float> alone;
    for(int case_id : {1,2,3,8,9,16,17,32,-1}) {
        const bool stress=case_id<0;
        const int m=std::abs(case_id);
        std::vector<__half> input(size_t(m)*H); std::vector<float> weights(2*MAXM,0);
        for(int j=0;j<2;++j) for(int t=0;t<m;++t) weights[j*MAXM+t]=j?shared:routed;
        for(int t=0;t<m;++t) for(int c=0;c<H;++c)
            input[size_t(t)*H+host_xh_pos(c)]=__float2half_rn(stress?64.f:float((t*7+c*3)%31-15)/512.f);
        CUDA_CHECK(cudaMemcpy(x.p,input.data(),input.size()*2,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(jw.p,weights.data(),weights.size()*4,cudaMemcpyHostToDevice));
        std::vector<int> selected(size_t(m)*TOPK);
        std::vector<float> selected_weights(size_t(m)*TOPK,0),shared_weights(m);
        for(int t=0;t<m;++t) {
            for(int k=0;k<TOPK;++k) selected[t*TOPK+k]=k;
            selected_weights[t*TOPK]=weights[t]; shared_weights[t]=weights[MAXM+t];
        }
        CUDA_CHECK(cudaMemcpy(selection.p,selected.data(),selected.size()*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(route_weight.p,selected_weights.data(),selected_weights.size()*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(shared_weight.p,shared_weights.data(),shared_weights.size()*4,cudaMemcpyHostToDevice));
        std::vector<int> rows(2*(MAXM+1),0);
        std::vector<float> compact_weights(2*MAXM,0);
        for(int j=0;j<2;++j) {
            rows[j*(MAXM+1)]=m;
            for(int slot=0;slot<m;++slot) {
                const int token=m-1-slot;
                rows[j*(MAXM+1)+1+slot]=token;
                compact_weights[j*MAXM+slot]=weights[j*MAXM+token];
            }
        }
        CUDA_CHECK(cudaMemcpy(jrow.p,rows.data(),rows.size()*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(grouped_weights.p,compact_weights.data(),compact_weights.size()*4,cudaMemcpyHostToDevice));
        std::vector<float> expected(size_t(m)*H,0),expected_act(size_t(2)*m*GRP);
        for(int j=0;j<2;++j) for(int t=0;t<m;++t) for(int c=0;c<GRP;++c) {
            const int gate_row=(c/8)*16+c%8;
            double g=0,u=0;
            for(int k=0;k<H;++k) {
                const float v=__half2float(input[size_t(t)*H+host_xh_pos(k)])*16.f;
                g+=group.gate[size_t(gate_row)*H+k]*double(group.scale_at(gate_row,k/128))*v;
                u+=group.gate[size_t(gate_row+8)*H+k]*double(group.scale_at(gate_row+8,k/128))*v;
            }
            expected_act[(size_t(j)*m+t)*GRP+c]=xh_round(float(g/(1+std::exp(-g))*u*weights[j*MAXM+t]));
        }
        for(int t=0;t<m;++t) for(int r=0;r<H;++r) {
            double v=0;
            for(int j=0;j<2;++j) for(int c=0;c<GRP;++c)
                v+=group.down[size_t(r)*GRP+c]*double(group.scale_at(r,0))*expected_act[(size_t(j)*m+t)*GRP+c];
            expected[size_t(t)*H+r]=float(v);
        }
        std::vector<float> first;
        for(const char* placement : {resident.p,mapped,cache.p,stage.p}) {
            const bool cold=placement==mapped;
            const uintptr_t pointers[2]={reinterpret_cast<uintptr_t>(placement)|1u,
                reinterpret_cast<uintptr_t>(placement+ExpertLayout<Bits>::bytes)|1u};
            CUDA_CHECK(cudaMemcpy(cold_ptr.p,pointers,sizeof(pointers),cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(touch.p,0,2)); CUDA_CHECK(cudaMemset(cold_count.p,0,4));
            k_jobs<<<1,512>>>(m,map.p,placement,ColdTab(cold_ptr.p,touch.p),cold?0:2,
                selection.p,route_weight.p,shared_weight.p,jobs.p,jw.p,count.p,cold_count.p,nullptr);
            decode_rows<Bits>(jobs.p,count.p,jw.p,x.p,act.p,y.p,m);
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned observed_cold=0;
            CUDA_CHECK(cudaMemcpy(&observed_cold,cold_count.p,4,cudaMemcpyDeviceToHost));
            require(observed_cold==(cold?2u:0u),"cold-group accounting mismatch");
            std::vector<float> actual(size_t(m)*H);
            CUDA_CHECK(cudaMemcpy(actual.data(),y.p,actual.size()*4,cudaMemcpyDeviceToHost));
            compare(actual,expected,1e-2);
            if(first.empty()) first=actual;
            else require(std::memcmp(first.data(),actual.data(),actual.size()*4)==0,"placement changes expert arithmetic");
            for(int gy : {1,2}) {
                if constexpr (Bits == 4) { k_moe_gu_g<<<dim3(16,gy),128>>>(jobs.p,count.p,jrow.p,grouped_weights.p,x.p,act.p); k_moe_dn_g<><<<H/16,256>>>(jobs.p,count.p,jrow.p,act.p,y.p,m); }
                else { k_moe_gu_g_w8<8><<<dim3(16,gy),128>>>(jobs.p,count.p,jrow.p,grouped_weights.p,x.p,act.p); k_moe_dn_g_w8<8><<<H/16,256>>>(jobs.p,count.p,jrow.p,act.p,y.p,m); }
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(actual.data(),y.p,actual.size()*4,cudaMemcpyDeviceToHost));
                compare(actual,expected,1e-2);
            }
            for(int route : {2,4,5,16}) {
                if(route==5 && m>8) continue;
                if(route==2) {
                    k_route2<<<1,512>>>(logits.p,m,map.p,placement,jobs.p,jw.p,count.p,1,
                        nullptr,ColdTab(cold_ptr.p,touch.p),cold?0:2,cold_count.p);
                } else if(route==4 || route==16) {
                    if(route==4) gemv_w8(W8{rq.p,rs.p,528,H},rx.p,H,logits.p,528,m,0);
                    else gemv_w16(W16{r16.p,528,H},rx.p,H,logits.p,528,m,0);
                    k_topk_rows<<<m,512>>>(logits.p,1,selection.p,route_weight.p,shared_weight.p,nullptr);
                    k_jobs<<<1,512>>>(m,map.p,placement,ColdTab(cold_ptr.p,touch.p),cold?0:2,
                        selection.p,route_weight.p,shared_weight.p,jobs.p,jw.p,count.p,cold_count.p,nullptr);
                } else {
                    CUDA_CHECK(cudaMemset(route_counter.p,0,4));
                    k_route_f<<<dim3((RF_TILES+3)/4,RF_SPLIT),512>>>(rq.p,rs.p,rx.p,m,fused_part.p,
                        route_counter.p,logits.p,selection.p,route_weight.p,shared_weight.p,nullptr,map.p,placement,
                        ColdTab(cold_ptr.p,touch.p),cold?0:2,jobs.p,jw.p,count.p,cold_count.p);
                }
                decode_rows<Bits>(jobs.p,count.p,jw.p,x.p,act.p,y.p,m);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(actual.data(),y.p,actual.size()*4,cudaMemcpyDeviceToHost));
                compare(actual,expected,1e-2);
            }
        }
        if(one_warp && !stress) {
            if(alone.empty()) alone.assign(first.begin(),first.begin()+H);
            else require(std::memcmp(alone.data(),first.data(),H*4)==0,"batch differs from alone with ordered down reduction");
        }
    }
    CUDA_CHECK(cudaFreeHost(host));
}
static std::vector<float> quantized_values(const std::vector<float>& values,int width) {
    std::vector<float> result(values.size());
    for(size_t off=0;off<values.size();off+=width) {
        float mx=0;
        for(int i=0;i<width;++i) mx=std::max(mx,std::fabs(values[off+i]/16.f));
        float scale=mx>0?mx/127.f:1.f;
        uint32_t raw; std::memcpy(&raw,&scale,4); raw&=~3u; std::memcpy(&scale,&raw,4);
        for(int i=0;i<width;++i) result[off+i]=float(std::nearbyint((values[off+i]/16.f)/scale))*scale*16.f;
    }
    return result;
}
template<int Bits,int G,bool BuildJobs=false> static void prefill_case() {
    g_grp_bytes = ExpertLayout<Bits>::bytes;
    CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(g_grp_bytes)));
    GroupFixture<Bits> group;
    Device<char> device(group.packed.size()*(BuildJobs?2:1));
    CUDA_CHECK(cudaMemcpy(device.p,group.packed.data(),group.packed.size(),cudaMemcpyHostToDevice));
    if constexpr(BuildJobs)
        CUDA_CHECK(cudaMemcpy(device.p+group.packed.size(),device.p,group.packed.size(),cudaMemcpyDeviceToDevice));
    const MoeJob w{reinterpret_cast<const uint4*>(device.p),reinterpret_cast<const __half*>(device.p+ExpertLayout<Bits>::gs),
                  reinterpret_cast<const uint4*>(device.p+ExpertLayout<Bits>::dq),reinterpret_cast<const __half*>(device.p+ExpertLayout<Bits>::ds)};
    for(int m : {1,2,3,8,9,16,17,32,33,64,65}) {
        if constexpr(BuildJobs) { if(m!=3 && m!=65) continue; }
        std::vector<__half> input(size_t(m)*H);
        std::vector<float> logical(size_t(m)*H),weights(m);
        std::vector<int> tokens(m);
        for(int t=0;t<m;++t) {
            tokens[t]=(t*3)%m; weights[t]=0.5f+float(t%3)/16.f;
            for(int c=0;c<H;++c) {
                const __half v=__float2half_rn(float((t*11+c*7)%31-15)/512.f);
                input[size_t(t)*H+host_xh_pos(c)]=v; logical[size_t(t)*H+c]=__half2float(v)*16.f;
            }
        }
        const auto qinput=quantized_values(logical,G);
        std::vector<PfJob> descriptors;
        for(int off=0;off<m;off+=PF_SHJ) for(int g=0;g<2;++g)
            descriptors.push_back(PfJob{w,off,std::min(PF_SHJ,m-off),int(descriptors.size())*PF_SHJ,g==0?2:0});
        const int nj=int(descriptors.size()),nact=nj*PF_SHJ;
        Device<PfJob> jobs(nj); Device<int> count(1),tl(size_t(m)*(TOPK+1)); Device<float> wl(size_t(m)*(TOPK+1)),output(size_t(m)*H);
        Device<__half> x(input.size()),act(size_t(nact)*GRP),saved(size_t(nact)*GRP),slots(size_t(m)*H);
        Device<int8_t> xq(size_t(m)*XQ_LD); Device<float2> xqs(size_t(m)*XQS_LD);
        Device<unsigned long long> fixed(size_t(m)*H);
        CUDA_CHECK(cudaMemcpy(jobs.p,descriptors.data(),nj*sizeof(PfJob),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(count.p,&nj,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tl.p,tokens.data(),m*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(wl.p,weights.data(),m*4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(x.p,input.data(),input.size()*2,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(act.p,0,size_t(nact)*GRP*2));
        std::vector<float> dn_pf_baseline[2]; std::vector<__half> dn_q_baseline[3];  // per-variant byte baselines across the four placements (BuildJobs)
        auto run_jobs=[&](const std::vector<PfJob>& list) {  // every kernel over the job list of the current placement
            k_xh_to_q<G><<<m,H/16>>>(x.p,xq.p,xqs.p);
            if constexpr (Bits == 4) k_moe_gu_q<G,1><<<2*nj,256>>>(jobs.p,count.p,tl.p,wl.p,xq.p,xqs.p,act.p); else k_moe_gu_q_w8<8,G,1><<<2*nj,256>>>(jobs.p,count.p,tl.p,wl.p,xq.p,xqs.p,act.p);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(saved.p,act.p,size_t(nact)*GRP*2,cudaMemcpyDeviceToDevice));
            std::vector<float> expected_act(size_t(m)*GRP);
            for(int t=0;t<m;++t) for(int c=0;c<GRP;++c) {
                const int r=(c/8)*16+c%8; double gate=0,up=0;
                for(int k=0;k<H;++k) {
                    const float value=qinput[size_t(tokens[t])*H+k];
                    gate+=group.gate[size_t(r)*H+k]*double(group.scale_at(r,k/128))*value;
                    up+=group.gate[size_t(r+8)*H+k]*double(group.scale_at(r+8,k/128))*value;
                }
                expected_act[size_t(t)*GRP+c]=xh_round(float(gate/(1+std::exp(-gate))*up*weights[t]));
            }
            // gu_q writes act[aoff + p] from the list position off + p (input row tl[off + p], weight wl[off + p]):
            // check the rows the ng > 0 jobs wrote (their ng == 0 pair duplicates them, rows past n stay memset);
            // with BuildJobs the list is the device router's (aoffs compact the groups per expert, not per 64-row job)
            std::vector<__half> saved_host(size_t(nact)*GRP);
            CUDA_CHECK(cudaMemcpy(saved_host.data(),saved.p,saved_host.size()*2,cudaMemcpyDeviceToHost));
            std::vector<float> act_actual,act_expected;
            for (const PfJob& pj : list) if (pj.ng > 0)
                for (int p = 0; p < pj.n; ++p) for (int c = 0; c < GRP; ++c) {
                    act_actual.push_back(__half2float(saved_host[size_t(pj.aoff+p)*GRP+host_xh_pos(c)])*16.f);
                    act_expected.push_back(expected_act[size_t(pj.off+p)*GRP+c]);
                }
            compare(act_actual,act_expected,1e-3);
            const auto qact=quantized_values(expected_act,GRP);
            std::vector<float> slot_expected(size_t(m)*H),float_expected(size_t(m)*H,0);
            for(int t=0;t<m;++t) for(int r=0;r<H;++r) {
                double qv=0,v=0;
                for(int c=0;c<GRP;++c) {
                    const double weight=group.down[size_t(r)*GRP+c]*double(group.scale_at(r,0))*2;
                    qv+=weight*qact[size_t(t)*GRP+c]; v+=weight*expected_act[size_t(t)*GRP+c];
                }
                slot_expected[size_t(t)*H+r]=__half2float(__float2half_rn(float(qv)/16.f))*16.f;
                float_expected[size_t(tokens[t])*H+r]+=float(v);
            }
            for(bool deterministic : {false,true}) {
                CUDA_CHECK(cudaMemset(output.p,0,size_t(m)*H*4));
                CUDA_CHECK(cudaMemset(fixed.p,0,size_t(m)*H*8));
                if constexpr (Bits == 4) k_moe_dn_pf<2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,tl.p,saved.p,output.p,deterministic?fixed.p:nullptr); else k_moe_dn_pf_w8<8,2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,tl.p,saved.p,output.p,deterministic?fixed.p:nullptr);
                if(deterministic) k_fx_to_f<<<256,256>>>(fixed.p,output.p,size_t(m)*H);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> actual(size_t(m)*H);
                CUDA_CHECK(cudaMemcpy(actual.data(),output.p,actual.size()*4,cudaMemcpyDeviceToHost));
                compare(actual,float_expected,1e-2);
                if constexpr(BuildJobs) {  // same variant, same bytes at every placement (the RMS compare above alone would pass on per-placement drift)
                    std::vector<float>& ref = dn_pf_baseline[deterministic?1:0];
                    if (ref.empty()) ref = actual;
                    else require(ref.size() == actual.size() && std::memcmp(ref.data(), actual.data(), actual.size()*4) == 0,
                        deterministic ? "deterministic dn_pf outputs differ across placements"
                                      : "non-deterministic dn_pf outputs differ across placements");
                }
            }
            k_act_to_q<<<(nact*8+255)/256,256>>>(act.p,nact);
            const int split=m/2; SlotBuf slot{slots.p,split,slots.p+size_t(split)*H};
            for(int tile : {1,2,3}) {
                CUDA_CHECK(cudaMemset(slots.p,0,size_t(m)*H*2));  // dn_q only rewrites the rows its jobs cover: every tile starts from zeroed slots
                if constexpr (Bits == 4) {
                    if(tile==1) k_moe_dn_q<1><<<dim3(H/16/4,nj),128>>>(jobs.p,count.p,act.p,slot);
                    else if(tile==2) k_moe_dn_q<2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,act.p,slot);
                    else k_moe_dn_q2<2><<<nj,256>>>(jobs.p,count.p,act.p,slot);
                } else {
                    if(tile==1) k_moe_dn_q_w8<8,1><<<dim3(H/16/4,nj),128>>>(jobs.p,count.p,act.p,slot);
                    else if(tile==2) k_moe_dn_q_w8<8,2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,act.p,slot);
                    else k_moe_dn_q2_w8<8,2><<<nj,256>>>(jobs.p,count.p,act.p,slot);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__half> halves(size_t(m)*H); std::vector<float> actual(halves.size());
                CUDA_CHECK(cudaMemcpy(halves.data(),slots.p,halves.size()*2,cudaMemcpyDeviceToHost));
                for(size_t i=0;i<actual.size();++i) actual[i]=__half2float(halves[i])*16.f;
                compare(actual,slot_expected,1e-2);
                if (m == 65) {
                    const int bounds[3] = {0, 64, m};
                    Device<int> cuts(3);
                    Device<__half> window(size_t(66) * H);
                    CUDA_CHECK(cudaMemcpy(cuts.p, bounds, sizeof(bounds), cudaMemcpyHostToDevice));
                    const __half sentinel = __float2half(123.f);
                    std::vector<__half> guarded(size_t(66) * H, sentinel);
                    for (int w = 0; w < 2; ++w) {
                        CUDA_CHECK(cudaMemcpy(window.p, guarded.data(), guarded.size() * 2, cudaMemcpyHostToDevice));
                        SlotBuf narrow{window.p + H, 64, nullptr};
                        narrow.cut = cuts.p;
                        narrow.p = w;
                        if constexpr (Bits == 4) {
                            if (tile == 1) k_moe_dn_q<1><<<dim3(H/16/4,nj),128>>>(jobs.p,count.p,act.p,narrow);
                            else if (tile == 2) k_moe_dn_q<2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,act.p,narrow);
                            else k_moe_dn_q2<2><<<nj,256>>>(jobs.p,count.p,act.p,narrow);
                        } else {
                            if (tile == 1) k_moe_dn_q_w8<8,1><<<dim3(H/16/4,nj),128>>>(jobs.p,count.p,act.p,narrow);
                            else if (tile == 2) k_moe_dn_q_w8<8,2><<<dim3(H/16/8,nj),128>>>(jobs.p,count.p,act.p,narrow);
                            else k_moe_dn_q2_w8<8,2><<<nj,256>>>(jobs.p,count.p,act.p,narrow);
                        }
                        CUDA_CHECK(cudaDeviceSynchronize());
                        std::vector<__half> got(guarded.size());
                        CUDA_CHECK(cudaMemcpy(got.data(), window.p, got.size() * 2, cudaMemcpyDeviceToHost));
                        require(std::memcmp(got.data(), guarded.data(), H * 2) == 0 &&
                                std::memcmp(got.data() + size_t(65) * H, guarded.data(), H * 2) == 0,
                                "quantized prefill window overwrote its canaries");
                        const size_t count = size_t(bounds[w + 1] - bounds[w]) * H;
                        require(std::memcmp(got.data() + H, halves.data() + size_t(bounds[w]) * H, count * 2) == 0,
                                "quantized prefill window differs from unsliced slot rows");
                    }
                }
                if constexpr(BuildJobs) {  // rows are slot-ordered, the slot order is the router's atomic fill order: compare by token
                    std::vector<__half> ordered(halves.size());
                    for(int s=0;s<m;++s) std::copy_n(halves.data()+size_t(s)*H,H,ordered.data()+size_t(tokens[s])*H);
                    std::vector<__half>& ref = dn_q_baseline[tile-1];
                    if (ref.empty()) ref = std::move(ordered);
                    else require(ref.size() == ordered.size() && std::memcmp(ref.data(), ordered.data(), ordered.size()*2) == 0,
                        tile==1 ? "dn_q tile 1 slot rows differ across placements"
                                : tile==2 ? "dn_q tile 2 slot rows differ across placements"
                                          : "dn_q2 slot rows differ across placements");
                }
            }
        };
        if constexpr(BuildJobs) {
            Device<int> map((NE+1)*NGRP),selected(size_t(m)*TOPK);
            Device<float> route_weights(size_t(m)*TOPK),shared_weights(m);
            std::vector<int> mapping((NE+1)*NGRP,-1),ids(size_t(m)*TOPK);
            std::vector<float> rw(size_t(m)*TOPK,0);
            mapping[0]=0; mapping[1]=1;
            for(int t=0;t<m;++t) {
                for(int k=0;k<TOPK;++k) ids[t*TOPK+k]=k;
                rw[t*TOPK]=weights[t];
            }
            CUDA_CHECK(cudaMemcpy(map.p,mapping.data(),mapping.size()*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(selected.p,ids.data(),ids.size()*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(route_weights.p,rw.data(),rw.size()*4,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(shared_weights.p,0,m*4));
            // grp_ptr must resolve the pair (mapping 0,1 are expert 0's groups) at every placement: resident (ndev
            // covers both, no table read), mapped host (entries tagged |1), device cache and staging ring (untagged
            // entries, ndev=0: the stand-ins for the slots the expert cache lends; the cold table itself is the real one)
            const size_t bytes=group.packed.size();
            Device<char> cache(2*bytes),stage(2*bytes);
            char* host=nullptr; char* mapped=nullptr;
            CUDA_CHECK(cudaHostAlloc(&host,2*bytes,cudaHostAllocMapped));
            std::memcpy(host,group.packed.data(),bytes); std::memcpy(host+bytes,group.packed.data(),bytes);
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped,host,0));
            CUDA_CHECK(cudaMemcpy(cache.p,host,2*bytes,cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(stage.p,host,2*bytes,cudaMemcpyHostToDevice));
            Device<uintptr_t> cold_ptr(2); Device<unsigned char> touch(2);
            for(int place=0;place<4;++place) {
                const bool table=place>0;  // the resident placement never reaches the table (li < ndev)
                const uintptr_t base=place==0?reinterpret_cast<uintptr_t>(device.p)
                    :place==1?reinterpret_cast<uintptr_t>(mapped)
                    :place==2?reinterpret_cast<uintptr_t>(cache.p):reinterpret_cast<uintptr_t>(stage.p);
                const uintptr_t tag=place==1?uintptr_t(1):uintptr_t(0);  // host-mapped entries carry |1, grp_ptr strips it
                const uintptr_t cold[2]={base|tag,(base+bytes)|tag};
                CUDA_CHECK(cudaMemcpy(cold_ptr.p,cold,sizeof(cold),cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(touch.p,0,2)); CUDA_CHECK(cudaMemset(count.p,0,4));
                CUDA_CHECK(cudaMemset(act.p,0,size_t(nact)*GRP*2));
                k_jobs_pf<<<1,512>>>(m,map.p,device.p,table?ColdTab(cold_ptr.p,touch.p):ColdTab(),table?0:2,
                    selected.p,route_weights.p,shared_weights.p,jobs.p,tl.p,wl.p,count.p,nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                int njobs=0; CUDA_CHECK(cudaMemcpy(&njobs,count.p,4,cudaMemcpyDeviceToHost));
                require(njobs==2*((m+PF_SHJ-1)/PF_SHJ),"prefill router emitted the wrong job count");
                std::vector<PfJob> emitted(njobs);
                CUDA_CHECK(cudaMemcpy(emitted.data(),jobs.p,njobs*sizeof(PfJob),cudaMemcpyDeviceToHost));
                for(int j=0;j<njobs;++j) {  // expert 0's chunks x local groups: group k is the placement's copy li=k
                    const int q=j/2,k=j%2; const MoeJob& gj=emitted[j].w;
                    require(reinterpret_cast<uintptr_t>(gj.gq)==base+uintptr_t(k)*bytes,"job gate_up address");
                    require(reinterpret_cast<uintptr_t>(gj.gs)==base+uintptr_t(k)*bytes+ExpertLayout<Bits>::gs,"job gate_up scale address");
                    require(reinterpret_cast<uintptr_t>(gj.dq)==base+uintptr_t(k)*bytes+ExpertLayout<Bits>::dq,"job down address");
                    require(reinterpret_cast<uintptr_t>(gj.ds)==base+uintptr_t(k)*bytes+ExpertLayout<Bits>::ds,"job down scale address");
                    require(emitted[j].off==q*PF_SHJ && emitted[j].n==std::min(PF_SHJ,m-q*PF_SHJ),"prefill job row extent");
                    require(emitted[j].aoff==k*m+q*PF_SHJ && emitted[j].ng==(k==0?2:0),"prefill job activation layout");
                }
                unsigned char touched[2]={0,0};
                CUDA_CHECK(cudaMemcpy(touched,touch.p,2,cudaMemcpyDeviceToHost));
                require(table?(touched[0]==1&&touched[1]==1):(touched[0]==0&&touched[1]==0),
                    "cold-group table touch does not match the placement");  // every read through the table touches
                CUDA_CHECK(cudaMemcpy(tokens.data(),tl.p,m*4,cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(weights.data(),wl.p,m*4,cudaMemcpyDeviceToHost));
                std::vector<int> occurrences(m,0);
                for(int i=0;i<m;++i) {
                    require(tokens[i]>=0 && tokens[i]<m,"prefill router emitted out-of-range token");
                    ++occurrences[tokens[i]];
                    require(weights[i]==0.5f+float(tokens[i]%3)/16.f,"prefill route weight belongs to another token");
                }
                for(int times:occurrences) require(times==1,"prefill router lost/duplicated token");
                run_jobs(emitted);
            }
            CUDA_CHECK(cudaFreeHost(host));
        } else run_jobs(descriptors);
    }
}
static uint8_t group_code(int group, int plane, int row, int col) {
    const unsigned key = (unsigned)(group*7919 + plane*104729 + row*37 + col*101);
    switch (key % 23) {
        case 0: return 0;
        case 1: return 128;
        case 2: return 255;
        case 3: return 1;
        case 4: return 254;
        default: return (uint8_t)(key*29u + row*7u + col*13u);
    }
}
static bf16 group_scale(int group, int plane, int row, int part) {
    return __float2bfloat16(0.5f + float((group*13 + plane*29 + row*3 + part*7) % 97) / 64.f);
}
static void make_group_record(int group, char* record) {
    auto* gate = (uint8_t*)record;
    auto* gs = (bf16*)(record + ExpertLayout<8>::gs);
    auto* down = (uint8_t*)(record + ExpertLayout<8>::dq);
    auto* ds = (bf16*)(record + ExpertLayout<8>::ds);
    for (int half=0;half<2;++half) for (int i=0;i<GRP;++i) {
        const int row=(i/8)*16+half*8+i%8;
        for (int c=0;c<H;++c) gate[(size_t)row*H+c]=group_code(group,half,i,c);
        for (int part=0;part<H/128;++part) gs[(size_t)row*(H/128)+part]=group_scale(group,half,i,part);
    }
    for (int row=0;row<H;++row) {
        for (int c=0;c<GRP;++c) down[(size_t)row*GRP+c]=group_code(group,2,row,c);
        ds[row]=group_scale(group,2,row,0);
    }
}
static void cold_group_copy_case() {
    constexpr int BATCH=4, GROUPS=2*BATCH+1;
    constexpr size_t GB=ExpertLayout<8>::bytes;
    Pinned staging(2*BATCH*GB), output(GROUPS*GB);
    Device<uint8_t> staged_device(2*BATCH*GB), scratch(BATCH*GB);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t events[2];
    for (auto& event : events) CUDA_CHECK(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
    bool recorded[2]={false,false};
    for (int first=0,batch=0;first<GROUPS;first+=BATCH,++batch) {
        const int slot=batch&1, count=std::min(BATCH,GROUPS-first);
        if (recorded[slot]) CUDA_CHECK(cudaEventSynchronize(events[slot]));
        char* hb=(char*)staging.p+(size_t)slot*BATCH*GB;
        char* db=(char*)staged_device.p+(size_t)slot*BATCH*GB;
        for (int b=0;b<count;++b) make_group_record(first+b,hb+(size_t)b*GB);
        CUDA_CHECK(cudaMemcpyAsync(db,hb,(size_t)count*GB,cudaMemcpyHostToDevice,stream));
        for (int b=0;b<count;++b) {
            char* src=db+(size_t)b*GB;
            char* dst=(char*)scratch.p+(size_t)b*GB;
            repack_w8((const int32_t*)src,(const bf16*)(src+ExpertLayout<8>::gs),2*GRP,H,
                      (uint4*)dst,(bf16*)(dst+ExpertLayout<8>::gs),stream);
            repack_w8((const int32_t*)(src+ExpertLayout<8>::dq),(const bf16*)(src+ExpertLayout<8>::ds),H,GRP,
                      (uint4*)(dst+ExpertLayout<8>::dq),(bf16*)(dst+ExpertLayout<8>::ds),stream);
            CUDA_CHECK(cudaMemcpyAsync(output.p+(size_t)(first+b)*GB,dst,GB,cudaMemcpyDeviceToHost,stream));
        }
        CUDA_CHECK(cudaEventRecord(events[slot],stream));
        recorded[slot]=true;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (auto& event : events) CUDA_CHECK(cudaEventDestroy(event));
    CUDA_CHECK(cudaStreamDestroy(stream));
    bool saw_zero=false,saw_center=false,saw_max=false,saw_one=false,saw_near_max=false;
    for (int group=0;group<GROUPS;++group) {
        std::vector<uint8_t> gate((size_t)2*GRP*H), down((size_t)H*GRP);
        std::vector<bf16> gs((size_t)2*GRP*(H/128)), ds(H);
        for (int half=0;half<2;++half) for (int i=0;i<GRP;++i) {
            const int row=(i/8)*16+half*8+i%8;
            for (int c=0;c<H;++c) {
                const uint8_t code=group_code(group,half,i,c);
                gate[(size_t)row*H+c]=code;
                saw_zero|=code==0; saw_center|=code==128; saw_max|=code==255; saw_one|=code==1; saw_near_max|=code==254;
            }
            for (int part=0;part<H/128;++part) gs[(size_t)row*(H/128)+part]=group_scale(group,half,i,part);
        }
        for (int row=0;row<H;++row) {
            for (int c=0;c<GRP;++c) down[(size_t)row*GRP+c]=group_code(group,2,row,c);
            ds[row]=group_scale(group,2,row,0);
        }
        const char* got=(const char*)output.p+(size_t)group*GB;
        check_packed_mapping((const uint8_t*)got,(const bf16*)(got+ExpertLayout<8>::gs),2*GRP,H,gate,gs);
        check_packed_mapping((const uint8_t*)(got+ExpertLayout<8>::dq),(const bf16*)(got+ExpertLayout<8>::ds),H,GRP,down,ds);
    }
    require(saw_zero&&saw_center&&saw_max&&saw_one&&saw_near_max,"cold group codes cover zero and byte extremes");
}
static void real_samples(const std::string& model) {
    SafeTensors tensors;
    // v2 body is a shard list (model-00001-of-000NN.safetensors); the legacy single model.safetensors
    // also works. MTP files are never body. SafeTensors indexes tensors across every opened shard.
    const auto path=model;
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(model)) {
        const auto name=e.path().filename().string();
        if (e.is_regular_file() && e.path().extension()==".safetensors" && name.rfind("model_mtp",0)!=0 &&
            name.rfind("mtp-",0)!=0 && name.rfind("ngram",0)!=0)
            files.push_back(e.path().string());
    }
    std::sort(files.begin(),files.end());
    if (files.empty()) throw std::runtime_error(model+": no body safetensors files");
    // SafeTensors::open parses every shard header here and validate_int8_tensor below checks the
    // shapes; the framing validator of the manifest route is checkpoint.h's own guarded open
    for (const auto& f : files) tensors.open(f);
    const std::string prefix="model.language_model.layers.0.mlp.experts.";
    const auto& gq=tensors.get(prefix+"gate_up_proj.weight_packed");
    const auto& gs=tensors.get(prefix+"gate_up_proj.weight_scale");
    const auto& dq=tensors.get(prefix+"down_proj.weight_packed");
    const auto& ds=tensors.get(prefix+"down_proj.weight_scale");
    checkpoint_detail::validate_int8_tensor(tensors,prefix+"gate_up_proj",{512,1280,2560},path);
    checkpoint_detail::validate_int8_tensor(tensors,prefix+"down_proj",{512,2560,640},path);
    for(int expert : {0,511}) for(int group : {0,4}) {
        std::vector<uint8_t> gate_codes(16*H),down_codes(16*GRP);
        std::vector<bf16> gate_scales(16*(H/128)),down_scales(16);
        for(int row=0;row<16;++row) {
            const int source_row=group*GRP+(group==4?120:0)+(row%8)+(row/8)*INTER;
            const size_t grow=size_t(expert)*1280+source_row;
            std::memcpy(gate_codes.data()+size_t(row)*H,gq.data+grow*H,H);
            std::memcpy(gate_scales.data()+size_t(row)*(H/128),gs.data+grow*(H/128)*2,(H/128)*2);
            const size_t drow=size_t(expert)*H+(row==15?H-1:row);
            std::memcpy(down_codes.data()+size_t(row)*GRP,dq.data+drow*INTER+group*GRP,GRP);
            std::memcpy(down_scales.data()+row,ds.data+(drow*NGRP+group)*2,2);
        }
        packing_case(16,H,std::move(gate_codes),std::move(gate_scales));
        packing_case(16,GRP,std::move(down_codes),std::move(down_scales));
    }
}
static void prefill_borrow_tails_case() {  // Worker::prefill_borrow_tails with a base of 2560 rows (host only, no CUDA)
    struct Row { int n; WeightFormat format; bool staged, lent, want; };
    static const Row rows[]={
        // at or below the base buffer: INT4 never takes the cache tails; INT8 only while it stages cold groups AND the
        // ring extension still lives in cache slots (then the staging needs the whole ring back)
        {512,WeightFormat::Int4,false,false,false},{512,WeightFormat::Int4,false,true,false},{512,WeightFormat::Int4,true,false,false},{512,WeightFormat::Int4,true,true,false},
        {512,WeightFormat::Int8,false,false,false},{512,WeightFormat::Int8,false,true,false},{512,WeightFormat::Int8,true,false,false},{512,WeightFormat::Int8,true,true,true},
        {2047,WeightFormat::Int4,false,false,false},{2047,WeightFormat::Int4,false,true,false},{2047,WeightFormat::Int4,true,false,false},{2047,WeightFormat::Int4,true,true,false},
        {2047,WeightFormat::Int8,false,false,false},{2047,WeightFormat::Int8,false,true,false},{2047,WeightFormat::Int8,true,false,false},{2047,WeightFormat::Int8,true,true,true},
        {2048,WeightFormat::Int4,false,false,false},{2048,WeightFormat::Int4,false,true,false},{2048,WeightFormat::Int4,true,false,false},{2048,WeightFormat::Int4,true,true,false},
        {2048,WeightFormat::Int8,false,false,false},{2048,WeightFormat::Int8,false,true,false},{2048,WeightFormat::Int8,true,false,false},{2048,WeightFormat::Int8,true,true,true},
        {2560,WeightFormat::Int4,false,false,false},{2560,WeightFormat::Int4,false,true,false},{2560,WeightFormat::Int4,true,false,false},{2560,WeightFormat::Int4,true,true,false},
        {2560,WeightFormat::Int8,false,false,false},{2560,WeightFormat::Int8,false,true,false},{2560,WeightFormat::Int8,true,false,false},{2560,WeightFormat::Int8,true,true,true},
        // past the base buffer the batch takes the tails whatever the format or the staging
        {2561,WeightFormat::Int4,false,false,true},{2561,WeightFormat::Int4,false,true,true},{2561,WeightFormat::Int4,true,false,true},{2561,WeightFormat::Int4,true,true,true},
        {2561,WeightFormat::Int8,false,false,true},{2561,WeightFormat::Int8,false,true,true},{2561,WeightFormat::Int8,true,false,true},{2561,WeightFormat::Int8,true,true,true},
    };
    for(const Row& r : rows)
        require(Worker::prefill_borrow_tails(r.format,r.n,2560,r.staged,r.lent)==r.want,"prefill borrow-tails rule");
}
__global__ void k_test_i8_unpack(const uint8_t* in, float* out_x4, float* out_x2) {
    const int i = threadIdx.x;  // 0..63: 4 bytes each -> all 256 byte values
    const uint32_t w = *reinterpret_cast<const uint32_t*>(in + 4 * i);
    uint32_t lo, hi;
    i8x4_h(w, lo, hi);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    out_x4[4 * i + 0] = f0.x; out_x4[4 * i + 1] = f0.y;
    out_x4[4 * i + 2] = f1.x; out_x4[4 * i + 3] = f1.y;
    const unsigned short* s2 = reinterpret_cast<const unsigned short*>(in + 4 * i);
    const uint32_t t0 = ta_i8x2(s2[0]), t1 = ta_i8x2(s2[1]);
    const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&t0));
    const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&t1));
    out_x2[4 * i + 0] = g0.x; out_x2[4 * i + 1] = g0.y;
    out_x2[4 * i + 2] = g1.x; out_x2[4 * i + 3] = g1.y;
}
static void int8_kv_case() {
    // 1) Bit-exactness of i8x4_h (q / 128.0) and ta_i8x2 (q) across all 256 signed byte values [-128, 127]
    {
        std::vector<uint8_t> bytes(256);
        for (int i = 0; i < 256; ++i) bytes[i] = uint8_t(int8_t(i - 128));
        Device<uint8_t> din(256); Device<float> dx4(256), dx2(256);
        CUDA_CHECK(cudaMemcpy(din.p, bytes.data(), 256, cudaMemcpyHostToDevice));
        k_test_i8_unpack<<<1, 64>>>(din.p, dx4.p, dx2.p);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gx4(256), gx2(256);
        CUDA_CHECK(cudaMemcpy(gx4.data(), dx4.p, 256 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gx2.data(), dx2.p, 256 * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; ++i) {
            const int q = i - 128;
            require(gx4[i] == float(q) / 128.f, "i8x4_h mismatch");
            require(gx2[i] == float(q), "ta_i8x2 mismatch");
            if (q == 0) {
                require(!std::signbit(gx4[i]) && !std::signbit(gx2[i]), "zero byte unpack negative zero");
            }
        }
    }
    // 2) End-to-end k_qsa_prep<false, true> + all INT8 KV attention kernels vs exact FP32 reference (and vs FP8 E4M3)
    constexpr int M = 36;  // > TA_KEYS (32) and > QD_KEYS (16), tests multi-tile + block selection + tail
    Plan p;
    p.rank = 0; p.ngpu = 1; p.q0 = 0; p.q1 = NQ; p.period = 4; p.own0 = 0; p.own = 4;
    const int ld = (2 * NQ + 2 * NKV) * HD;
    std::vector<float> hproj(size_t(M) * ld, 0.f);
    std::vector<bf16> hqn(HD), hkn(HD);
    for (int d = 0; d < HD; ++d) {
        hqn[d] = __float2bfloat16(0.15f * std::sin(float(d) * 0.11f));
        hkn[d] = __float2bfloat16(0.15f * std::cos(float(d) * 0.07f));
    }
    for (int t = 0; t < M; ++t) {
        for (int h = 0; h < NQ; ++h)
            for (int d = 0; d < HD; ++d)
                hproj[size_t(t) * ld + h * HD + d] = std::sin(float((t + 1) * 13 + h * 7 + d * 3) * 0.17f) * 2.5f;
        const int kvo = 2 * NQ * HD;
        for (int kvh = 0; kvh < NKV; ++kvh)
            for (int d = 0; d < HD; ++d) {
                const float outlier = (d == ((t * 7 + kvh * 13) % HD)) ? 4.5f : 1.0f;
                hproj[size_t(t) * ld + kvo + kvh * HD + d] = outlier * std::cos(float((t + 1) * 19 + kvh * 29 + d * 5) * 0.13f) * 2.0f;
                hproj[size_t(t) * ld + kvo + (NKV + kvh) * HD + d] = outlier * std::sin(float((t + 1) * 23 + kvh * 31 + d * 11) * 0.09f) * 3.0f;
            }
    }
    Device<float> dproj(hproj.size()), dqb(size_t(M) * (NQ + 4) * HD);
    Device<bf16> dqn(HD), dkn(HD);
    Device<int> dpos0(1);
    const int pos0_v = 0;
    CUDA_CHECK(cudaMemcpy(dproj.p, hproj.data(), hproj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dqn.p, hqn.data(), HD * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkn.p, hkn.data(), HD * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpos0.p, &pos0_v, 4, cudaMemcpyHostToDevice));
    Device<uint8_t> kc_i8(size_t(M) * NKV * HD), vc_i8(size_t(M) * NKV * HD);
    Device<float> ks_i8(size_t(M) * NKV), vs_i8(size_t(M) * NKV);
    Device<uint8_t> kc_f8(size_t(M) * NKV * HD), vc_f8(size_t(M) * NKV * HD);
    Device<float> ks_f8(size_t(M) * NKV), vs_f8(size_t(M) * NKV);
    k_qsa_prep<false, true><<<dim3(NQ + 4, M), 256>>>(dproj.p, ld, dqn.p, dkn.p, dpos0.p, dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, p, NQ, 0, MmPos());
    k_qsa_prep<false, false><<<dim3(NQ + 4, M), 256>>>(dproj.p, ld, dqn.p, dkn.p, dpos0.p, dqb.p, kc_f8.p, vc_f8.p, ks_f8.p, vs_f8.p, p, NQ, 0, MmPos());
    CUDA_CHECK(cudaDeviceSynchronize());
    // Exact FP32 reference from unquantized Q / K / V in dqb, plus exact mathematical symmetric INT8 reference
    std::vector<float> hqb(size_t(M) * (NQ + 4) * HD);
    CUDA_CHECK(cudaMemcpy(hqb.data(), dqb.p, hqb.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> hk_i8(size_t(M) * NKV * HD), hv_i8(size_t(M) * NKV * HD);
    auto quant_i8_row = [](const float* src, float* dst) {
        float mx = 0.f;
        for (int d = 0; d < HD; ++d) mx = std::max(mx, std::fabs(src[d]));
        const float sc = mx > 0.f ? mx / 127.f : 1.f;
        for (int d = 0; d < HD; ++d) {
            const int qi = std::max(-127, std::min(127, int(std::nearbyint(src[d] / sc))));
            dst[d] = float(qi) * sc;
        }
    };
    for (int t = 0; t < M; ++t) for (int kvh = 0; kvh < NKV; ++kvh) {
        quant_i8_row(&hqb[(size_t(t) * (NQ + 4) + NQ + kvh) * HD], &hk_i8[(size_t(t) * NKV + kvh) * HD]);
        quant_i8_row(&hqb[(size_t(t) * (NQ + 4) + NQ + NKV + kvh) * HD], &hv_i8[(size_t(t) * NKV + kvh) * HD]);
    }
    auto cpu_attn = [&](bool use_i8) {
        std::vector<float> out(size_t(M) * NQ * HD, 0.f);
        for (int t = 0; t < M; ++t) for (int h = 0; h < NQ; ++h) {
            const int kvh = h / (NQ / NKV);
            const float* q = &hqb[(size_t(t) * (NQ + 4) + h) * HD];
            std::vector<double> scores(t + 1);
            double mx = -1e300;
            for (int r = 0; r <= t; ++r) {
                const float* k = use_i8 ? &hk_i8[(size_t(r) * NKV + kvh) * HD]
                                        : &hqb[(size_t(r) * (NQ + 4) + NQ + kvh) * HD];
                double s = 0;
                for (int d = 0; d < HD; ++d) s += double(q[d]) * (1.0 / 16.0) * double(k[d]);
                scores[r] = s; mx = std::max(mx, s);
            }
            double l = 0;
            std::vector<double> acc(HD, 0.0);
            for (int r = 0; r <= t; ++r) {
                const double w = std::exp(scores[r] - mx);
                l += w;
                const float* v = use_i8 ? &hv_i8[(size_t(r) * NKV + kvh) * HD]
                                        : &hqb[(size_t(r) * (NQ + 4) + NQ + NKV + kvh) * HD];
                for (int d = 0; d < HD; ++d) acc[d] += w * double(v[d]);
            }
            for (int d = 0; d < HD; ++d) out[(size_t(t) * NQ + h) * HD + d] = float(acc[d] / l);
        }
        return out;
    };
    const auto ref = cpu_attn(false);
    const auto ref_q_i8 = cpu_attn(true);
    auto norm_rms = [&](const std::vector<float>& raw, const std::vector<float>& exp) {
        double err = 0, nrm = 0;
        for (int t = 0; t < M; ++t) for (int h = 0; h < NQ; ++h) {
            const float* o = &raw[(size_t(t) * NQ + h) * (HD + 2)];
            const float L = o[HD + 1];
            require(std::isfinite(L) && L > 0.f, "attention L nonfinite/nonpositive");
            for (int d = 0; d < HD; ++d) {
                const float v = o[d] / L, e = exp[(size_t(t) * NQ + h) * HD + d];
                require(std::isfinite(v), "attention output nonfinite");
                const double df = double(v) - double(e);
                err += df * df; nrm += double(e) * double(e);
            }
        }
        return std::sqrt(err / std::max(nrm, 1e-30));
    };
    Device<float> dout(size_t(M) * NQ * (HD + 2));
    Device<unsigned> dseq(1), ddone(1);
    CUDA_CHECK(cudaMemset(dseq.p, 0, 4));
    CUDA_CHECK(cudaMemset(ddone.p, 0, 4));
    Xchg xq{}; xq.seq = dseq.p; xq.done = ddone.p;
    AttnDst dst{}; dst.o[0] = dout.p;
    auto fetch_out = [&]() {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> o(size_t(M) * NQ * (HD + 2));
        CUDA_CHECK(cudaMemcpy(o.data(), dout.p, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    };
    // Scalar FP8 baseline vs Scalar INT8
    k_qsa_attn<false><<<dim3(NQ, M), 256>>>(dqb.p, kc_f8.p, vc_f8.p, ks_f8.p, vs_f8.p, dpos0.p, dout.p, p);
    const double rms_fp8 = norm_rms(fetch_out(), ref);
    k_qsa_attn<true><<<dim3(NQ, M), 256>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dout.p, p);
    const auto o_scalar = fetch_out();
    const double rms_i8 = norm_rms(o_scalar, ref);
    require(norm_rms(o_scalar, ref_q_i8) < 1e-5, "INT8 KV scalar attention mismatch vs exact INT8 math");
    require(rms_i8 < 2.5e-2, "INT8 KV scalar attention RMS too high");
    require(rms_i8 < rms_fp8, "INT8 KV should be more accurate than FP8 E4M3");
    std::vector<float> ref_i8(size_t(M) * NQ * HD);
    for (int t = 0; t < M; ++t) for (int h = 0; h < NQ; ++h) {
        const float* o = &o_scalar[(size_t(t) * NQ + h) * (HD + 2)];
        for (int d = 0; d < HD; ++d) ref_i8[(size_t(t) * NQ + h) * HD + d] = o[d] / o[HD + 1];
    }
    // All remaining INT8 KV reader kernels must agree with scalar INT8 and FP32 ref
    k_qsa_attn_b<true><<<dim3(NQ, M), 256>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dout.p, p, xq, nullptr, nullptr, 0);
    require(norm_rms(fetch_out(), ref_i8) < 1e-5, "k_qsa_attn_b<true> mismatch");
    k_qsa_attn_rows<true><<<dim3(NQ, (M + 7) / 8), 256>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dout.p, p, xq, nullptr, nullptr, 0, M);
    require(norm_rms(fetch_out(), ref_i8) < 1e-5, "k_qsa_attn_rows<true> mismatch");
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TA_SMEM));
    k_qsa_attn_tc<true><<<dim3(NQ, (M + TA_ROWS - 1) / TA_ROWS), 128, TA_SMEM>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dout.p, p, xq, M);
    require(norm_rms(fetch_out(), ref_i8) < 1.5e-3, "k_qsa_attn_tc<true> mismatch");
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_attn_tc2<2, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TB_SMEM));
    k_qsa_attn_tc2<2, false, false, true><<<dim3(NQ / 2, (M + 31) / 32, 1), 128, TB_SMEM>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dst, p, xq, M);
    require(norm_rms(fetch_out(), ref_i8) < 1.5e-3, "k_qsa_attn_tc2<true> mismatch");
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    k_qsa_dec<false, 0, false, true><<<dim3(NKV, M, 1), 128, QD_SMEM>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dst, p, xq, nullptr, nullptr, 0);
    require(norm_rms(fetch_out(), ref_i8) < 1.5e-3, "k_qsa_dec<false,0,false,true> mismatch");
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    k_qsa_dec<true, 0, false, true><<<dim3(NKV, M, 1), 128, QD_SMEM1>>>(dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dst, p, xq, nullptr, nullptr, 0);
    require(norm_rms(fetch_out(), ref_i8) < 1.5e-3, "k_qsa_dec<true,0,false,true> mismatch");
    // k_qsa_pfsel<true, true, false, true> with explicit block selection covering all complete blocks + tail
    const int lbmax = (M + IDX_R - 1) / IDX_R + 4;
    std::vector<int> hsel(size_t(M) * lbmax, 0), hnsel(M, 0);
    for (int t = 0; t < M; ++t) {
        hnsel[t] = (t + 1) / IDX_R;
        for (int b = 0; b < hnsel[t]; ++b) hsel[size_t(t) * lbmax + b] = b;
    }
    const int ngrp = (M + QP_R - 1) / QP_R;
    Device<int> dsel(hsel.size()), dnsel(M), du_U(ngrp), du_ublk(size_t(ngrp) * QP_UMAX);
    Device<unsigned char> du_um(size_t(ngrp) * QP_UMAX);
    CUDA_CHECK(cudaMemcpy(dsel.p, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnsel.p, hnsel.data(), M * 4, cudaMemcpyHostToDevice));
    QpUnion qu{du_U.p, du_ublk.p, du_um.p, nullptr, 1};
    k_qpf_union<<<ngrp, 256, size_t((lbmax + 31) / 32) * 4>>>(dsel.p, dnsel.p, M, lbmax, qu);
    const size_t pfs_smem = qpf_smem(lbmax);
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_pfsel<true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pfs_smem));
    k_qsa_pfsel<true, true, false, true><<<dim3(NKV, ngrp, 1), QP_W * 32, pfs_smem>>>(
        dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, dpos0.p, dst, p, xq, dsel.p, dnsel.p, lbmax, M, nullptr, false, 0, qu, 0);
    require(norm_rms(fetch_out(), ref_i8) < 2.5e-3, "k_qsa_pfsel<true,true,false,true> mismatch");
    // 3) Non-finite guard: NaN in K0 and +Inf in V1 must produce NaN scales in INT8 KV mode
    {
        std::vector<float> badproj(ld, 1.f);
        const int kvo = 2 * NQ * HD;
        badproj[kvo + 7] = std::numeric_limits<float>::quiet_NaN();
        badproj[kvo + (NKV + 1) * HD + 13] = std::numeric_limits<float>::infinity();
        Device<float> dbad(ld);
        CUDA_CHECK(cudaMemcpy(dbad.p, badproj.data(), ld * 4, cudaMemcpyHostToDevice));
        k_qsa_prep<false, true><<<dim3(NQ + 4, 1), 256>>>(dbad.p, ld, dqn.p, dkn.p, dpos0.p, dqb.p, kc_i8.p, vc_i8.p, ks_i8.p, vs_i8.p, p, NQ, 0, MmPos());
        CUDA_CHECK(cudaDeviceSynchronize());
        float hks[NKV], hvs[NKV];
        CUDA_CHECK(cudaMemcpy(hks, ks_i8.p, sizeof(hks), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvs, vs_i8.p, sizeof(hvs), cudaMemcpyDeviceToHost));
        require(std::isnan(hks[0]) && std::isfinite(hks[1]), "INT8 KV NaN K scale guard");
        require(std::isfinite(hvs[0]) && std::isnan(hvs[1]), "INT8 KV Inf V scale guard");
    }
    std::printf("int8_kv_case: ok (INT8 RMS %.5g < FP8 RMS %.5g)\n", rms_i8, rms_fp8);
}
static void cpu_lane_case() {
    g_grp_bytes = ExpertLayout<8>::bytes;
    CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(g_grp_bytes)));
    GroupFixture<8> group;
    const size_t gb = group.packed.size();
    require(gb == GRP_BYTES8, "GRP_BYTES8 size mismatch");

    // 1) Standalone CPU kernel parity vs exact FP64 reference across nr = 1, 2, 3, 4, 7 and modes 0 (AVX2 i16), 1 (AVX2 f32), 2 (scalar)
    const int M = 8;
    std::vector<uint16_t> x_bf16(size_t(M) * H);
    std::vector<float> x_f32(size_t(M) * H);
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < H; ++k) {
            // Realistic hidden-state range (~[-5, +5]) so GroupFixture<8>'s 1/8192 scale produces O(1) SwiGLU activations
            // (avoiding artificial FP16 subnormal underflow in GPU store_xh when comparing GPU vs CPU!)
            const float v = float(((t * 13 + k * 7) % 41) - 20) * 0.25f;
            const bf16 b = __float2bfloat16(v);
            uint16_t u = 0;
            std::memcpy(&u, &b, 2);
            x_bf16[size_t(t) * H + k] = u;
            x_f32[size_t(t) * H + k] = __bfloat162float(b);
        }
    }
    for (int nr : {1, 2, 3, 4, 7}) {
        uint8_t rows[kCpuLaneMaxRows] = {};
        float weights[kCpuLaneMaxRows] = {};
        for (int u = 0; u < nr; ++u) {
            rows[u] = uint8_t((u * 3 + 1) % M);
            weights[u] = 0.15f + 0.07f * float(u);
        }
        std::vector<float> ref(size_t(M) * H, 0.0f);
        for (int u = 0; u < nr; ++u) {
            const int r = rows[u];
            double act[GRP];
            for (int c = 0; c < GRP; ++c) {
                const int gate_row = (c / 8) * 16 + c % 8;
                double g = 0.0, up = 0.0;
                for (int k = 0; k < H; ++k) {
                    const double xv = x_f32[size_t(r) * H + k];
                    g += double(group.gate[size_t(gate_row) * H + k]) * double(group.scale_at(gate_row, k / 128)) * xv;
                    up += double(group.gate[size_t(gate_row + 8) * H + k]) * double(group.scale_at(gate_row + 8, k / 128)) * xv;
                }
                act[c] = (g / (1.0 + std::exp(-g))) * up * double(weights[u]);
            }
            for (int o = 0; o < H; ++o) {
                double s = 0.0;
                for (int c = 0; c < GRP; ++c)
                    s += double(group.down[size_t(o) * GRP + c]) * double(group.scale_at(o, 0)) * act[c];
                ref[size_t(r) * H + o] += float(s);
            }
        }
        for (int mode : {2, 1, 0}) {
            std::vector<float> got(size_t(M) * H, 0.0f);
            qfn_cpu_eval_group_test(reinterpret_cast<const uint8_t*>(group.packed.data()), x_bf16.data(), M, rows, weights, nr, got.data(), mode);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = double(got[i]) - double(ref[i]);
                num += d * d;
                den += double(ref[i]) * double(ref[i]);
            }
            const double rel = std::sqrt(num / std::max(den, 1e-12));
            const double tol = (mode == 0) ? 1e-3 : 5e-5;
            if (!(rel < tol)) {
                std::fprintf(stderr, "cpu_lane_case FAIL: nr=%d mode=%d rel_l2=%.6g (tol=%.6g)\n", nr, mode, rel, tol);
                fails++;
            }
        }
    }

    // 2) End-to-end GPU k_cpu_split + GPU MoE + k_cpu_lane_add inside a captured & replayed CUDA Graph
    const int n_cold = 4, n_res = 2, n_tot = n_cold + n_res;
    char* h_cold = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_cold, size_t(n_cold) * gb, cudaHostAllocMapped | cudaHostAllocPortable));
    char* d_cold = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_cold, h_cold, 0));
    for (int i = 0; i < n_cold; ++i) std::memcpy(h_cold + size_t(i) * gb, group.packed.data(), gb);
    Device<char> d_res(size_t(n_res) * gb);
    for (int i = 0; i < n_res; ++i) CUDA_CHECK(cudaMemcpy(d_res.p + size_t(i) * gb, group.packed.data(), gb, cudaMemcpyHostToDevice));

    // Reference GPU-only output (all 6 jobs on GPU)
    const int m = 4;
    Device<bf16> dx_bf16(size_t(m) * H);
    CUDA_CHECK(cudaMemcpy(dx_bf16.p, x_bf16.data(), size_t(m) * H * 2, cudaMemcpyHostToDevice));
    std::vector<__half> h_xh(size_t(m) * H);
    for (int t = 0; t < m; ++t)
        for (int k = 0; k < H; ++k)
            h_xh[size_t(t) * H + host_xh_pos(k)] = __float2half_rn(x_f32[size_t(t) * H + k] / 16.0f);
    Device<__half> d_xh(size_t(m) * H), d_act(size_t(n_tot) * MAXM * GRP);
    CUDA_CHECK(cudaMemcpy(d_xh.p, h_xh.data(), h_xh.size() * 2, cudaMemcpyHostToDevice));

    std::vector<MoeJob> h_jobs(n_tot);
    auto make_job = [](const char* b) {
        MoeJob jb;
        jb.gq = reinterpret_cast<const uint4*>(b);
        jb.gs = reinterpret_cast<const __half*>(b + ExpertLayout<8>::gs);
        jb.dq = reinterpret_cast<const uint4*>(b + ExpertLayout<8>::dq);
        jb.ds = reinterpret_cast<const __half*>(b + ExpertLayout<8>::ds);
        return jb;
    };
    for (int i = 0; i < n_cold; ++i) h_jobs[i] = make_job(d_cold + size_t(i) * gb);
    for (int i = 0; i < n_res; ++i) h_jobs[n_cold + i] = make_job(d_res.p + size_t(i) * gb);

    std::vector<float> h_jw(size_t(n_tot) * MAXM, 0.0f);
    for (int j = 0; j < n_tot; ++j)
        for (int t = 0; t < m; ++t)
            h_jw[j * MAXM + t] = ((j + t) % 2 == 0) ? (0.1f + 0.05f * float(j)) : 0.0f;

    Device<MoeJob> d_jobs(n_tot), d_jobs_src(n_tot), d_jobs_tmp(n_tot);
    Device<float> d_jw(size_t(n_tot) * MAXM), d_jw_src(size_t(n_tot) * MAXM), d_jw_tmp(size_t(n_tot) * MAXM);
    Device<int> d_jrow(size_t(n_tot) * (MAXM + 1)), d_jrow_tmp(size_t(n_tot) * (MAXM + 1));
    Device<int> d_njobs(1), d_njobs_src(1);
    Device<float> d_y_ref(size_t(m) * H), d_y(size_t(m) * H);
    Device<unsigned long long> d_seq(1);
    CUDA_CHECK(cudaMemcpy(d_jobs_src.p, h_jobs.data(), size_t(n_tot) * sizeof(MoeJob), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_jw_src.p, h_jw.data(), h_jw.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_njobs_src.p, &n_tot, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_seq.p, 0, 8));

    // GPU-only reference
    k_moe_gu_w8<8, 1><<<dim3(16, n_tot), 128>>>(d_jobs_src.p, d_njobs_src.p, d_jw_src.p, d_xh.p, d_act.p, m);
    k_moe_dn_w8<8, 1><<<H / 16, 256>>>(d_jobs_src.p, d_njobs_src.p, d_act.p, d_y_ref.p, m);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y_gpu_ref(size_t(m) * H);
    CUDA_CHECK(cudaMemcpy(y_gpu_ref.data(), d_y_ref.p, y_gpu_ref.size() * 4, cudaMemcpyDeviceToHost));

    // Live QfnCpuLane with mapped pinned mailbox
    void* mb_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&mb_raw, sizeof(QfnCpuMailbox), cudaHostAllocMapped | cudaHostAllocPortable));
    void* mb_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mb_dev, mb_raw, 0));
    QfnCpuConfig cfg;
    cfg.ngpu = 1;
    cfg.threads = 4;
    cfg.pct_single = 50;
    cfg.min_cold = 2;
    cfg.spin_us = 1000;
    {
        QfnCpuLane lane(static_cast<QfnCpuMailbox*>(mb_raw), static_cast<QfnCpuMailbox*>(mb_dev),
                        [](void* p) { if (p) (void)cudaFreeHost(p); }, cfg);
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        // Capture a CUDA graph with 4 layers (pct=100, pct=50, pct=100 capped max_cpu=2, min_cold=10 bypass) and replay 5 times!
        struct ModeCase { int pct; int min_cold; int max_cpu; int par; };
        const ModeCase cases[4] = {{100, 1, 0, 0}, {50, 1, 0, 1}, {100, 1, 2, 2}, {50, 10, 0, 3}};
        for (const auto& tc : cases) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            CUDA_CHECK(cudaMemcpyAsync(d_jobs.p, d_jobs_src.p, size_t(n_tot) * sizeof(MoeJob), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_jw.p, d_jw_src.p, h_jw.size() * 4, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_njobs.p, d_njobs_src.p, 4, cudaMemcpyDeviceToDevice, st));
            k_cpu_split<false><<<1, 256, 0, st>>>(
                d_jobs.p, d_jw.p, d_jrow.p, d_njobs.p, d_jobs_tmp.p, d_jw_tmp.p, d_jrow_tmp.p,
                dx_bf16.p, m, 0, reinterpret_cast<uintptr_t>(d_cold), reinterpret_cast<uintptr_t>(d_cold) + size_t(n_cold) * gb,
                reinterpret_cast<uintptr_t>(h_cold), tc.pct, tc.min_cold, tc.max_cpu, &lane.mailbox_dev()->slots[tc.par], d_seq.p);
            k_moe_gu_w8<8, 1><<<dim3(16, n_tot), 128, 0, st>>>(d_jobs.p, d_njobs.p, d_jw.p, d_xh.p, d_act.p, m);
            k_moe_dn_w8<8, 1><<<H / 16, 256, 0, st>>>(d_jobs.p, d_njobs.p, d_act.p, d_y.p, m);
            k_cpu_lane_add<<<1, 256, 0, st>>>(d_y.p, &lane.mailbox_dev()->slots[tc.par], d_seq.p, 1, m);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));

            for (int rep = 0; rep < 5; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(exec, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<float> got(size_t(m) * H);
                CUDA_CHECK(cudaMemcpy(got.data(), d_y.p, got.size() * 4, cudaMemcpyDeviceToHost));
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = double(got[i]) - double(y_gpu_ref[i]);
                    num += d * d;
                    den += double(y_gpu_ref[i]) * double(y_gpu_ref[i]);
                }
                const double rel = std::sqrt(num / std::max(den, 1e-12));
                const double tol = (tc.min_cold > n_cold) ? 1e-6 : 2e-3;
                if (!(rel < tol)) {
                    std::fprintf(stderr, "cpu_lane_case graph FAIL: pct=%d min_cold=%d rep=%d rel_l2=%.6g\n",
                                 tc.pct, tc.min_cold, rep, rel);
                    fails++;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
        }
        CUDA_CHECK(cudaStreamDestroy(st));
        require(lane.stats().layers_offloaded.load() == 15, "expected 15 offloaded graph replays");
        require(lane.stats().jobs_offloaded.load() == 5 * (n_cold + n_cold / 2 + 2), "expected exact offloaded job count (incl. max_cpu=2 cap)");
    }
    CUDA_CHECK(cudaFreeHost(h_cold));
    std::printf("cpu_lane_case: ok (AVX2=%d, graph replay + bypass + parity verified)\n", qfn_cpu_has_avx2() ? 1 : 0);
}
int main() {
    try {
        CUDA_CHECK(cudaSetDevice(0));
        gemv_workspace_init();
        prefill_borrow_tails_case();
        int8_kv_case();
        cpu_lane_case();
        packing_case(16,128); packing_case(32,256); packing_case(48,640); packing_case(32,2560);
        cold_group_copy_case();
        for(int one_warp : {0,1}) {
            CUDA_CHECK(cudaMemcpyToSymbol(g_moe_dn_1w,&one_warp,sizeof(one_warp)));
            expert_case<4>(); expert_case<8>();
        }
        prefill_case<4,64>(); prefill_case<8,64>(); prefill_case<8,128>();
        prefill_case<4,64,true>(); prefill_case<8,64,true>();
        if(const char* model=std::getenv("INT8_MODEL")) real_samples(model);
        if (fails) return 1;
        std::printf("flash_int8_unit: ok\n");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"flash_int8_unit: %s\n",e.what()); return 1; }
}
