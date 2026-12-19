#pragma once
// [d14-200-ud-types]: the expert format of one layer from its three routed-expert GGUF tensors (type per tensor from
// the tensor info: a layer may mix types, nothing comes from metadata). Shared by the loader (load_gguf_hooks.h gg_setup)
// and tests/gguf_types_load_test.
#include <string>

#include "engine.h"
#include "format_gguf_iq.h"
#include "load_gguf.h"

namespace dsv4 {

// (XFmt)255 and *err set when the layer cannot be served: a tensor missing, a type without a decoder, wrong dims, gate
// and up of different types (the decode GEMV takes one format for both)
inline XFmt gg_layer_fmt(const GgufModel& M, int l, std::string* err) {
    XFmt mf[3];
    for (int m = 0; m < 3; m++) {
        const GgTensor* t = M.expert_tensor(l, m);
        if (!t) {
            *err = "layer " + std::to_string(l) + " matrix " + std::to_string(m) + " missing";
            return (XFmt)255;
        }
        mf[m] = gg_mat_fmt(t->type);
        if (mf[m] == (XFmt)255) {
            *err = t->name + " is " + gg_type_name(t->type) + " (supported: IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_S, IQ2_XS, Q2_K)";
            return (XFmt)255;
        }
        const uint64_t K = m < 2 ? D : INTER, N = m < 2 ? INTER : D;
        if (!(t->sized && t->ne.size() == 3 && t->ne[0] == K && t->ne[1] == N && t->ne[2] == NE)) {
            *err = t->name + " dims";
            return (XFmt)255;
        }
    }
    if (mf[0] != mf[1]) {
        *err = "layer " + std::to_string(l) + " gate " + gg_type_name(gg_type_of(mf[0])) + " / up " + gg_type_name(gg_type_of(mf[1])) +
               " types differ (the decode GEMV takes one)";
        return (XFmt)255;
    }
    const XFmt f = gg_expert_fmt(mf[0], mf[1], mf[2]);
    if (f == (XFmt)255 || !is_gg(f)) {
        *err = "layer " + std::to_string(l) + ": no expert format for this type mix";
        return (XFmt)255;
    }
    return f;
}

}  // namespace dsv4
