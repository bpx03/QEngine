// [dsv4-images] The engine's side of images (vision_rows.h). Piece of engine.cu behind load_util.cuh's helpers, inside namespace dsv4.
// DSV4_IMAGES: the checkpoint's vision.safetensors, set by the server when it takes images. It holds the vendor's bias_vl of every layer beside the encoder's weights

static float* img_bias(Engine* E, int l) {
    const TensorInfo& t = E->img_st->get("layers." + std::to_string(l) + ".ffn.gate.bias_vl");
    DCHECK(t.dtype == "F32" && t.nbytes == NE * 4, "bias_vl of layer %d: %s, %zu bytes", l, t.dtype.c_str(), t.nbytes);
    return up_f32(t);
}
// before the first layer of the tokens at s .. s + n - 1: which of them are positions of an image, on every card, in the order of its stream
static void img_begin(Engine* E, int s, int n) {
    E->img_on = false;
    E->img_a = 0;
    if (E->images.empty()) return;
    E->img_mask.assign(n, 0);
    for (int i = 0; i < n; i++) if (E->toks[s + i] >= IMG_TOKEN) E->img_mask[i] = 1, E->img_on = true;
    if (!E->img_on) return;
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaMemcpyAsync(c.d_img, E->img_mask.data(), n, cudaMemcpyHostToDevice, c.st));   // (pageable: the driver has the bytes when the call returns)
    }
}
static const uint8_t* img_mask(const Engine* E, const Card& c, int i0) { return E->img_on ? c.d_img + E->img_a + i0 : nullptr; }
struct ImgEnd { Engine* E; ~ImgEnd() { E->img_on = false; } };   // behind forward(): steps of the graph and of the drafter have no row of an image
