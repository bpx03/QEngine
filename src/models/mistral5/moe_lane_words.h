// The lane of a step: the words that the card's side (kernels) and the host's side (moe_placer.cuh) share, in ONE place. Only constants and one rule: device code may include it.
// As agreed with the kernels' owner on 12-23 (his protocol; the count rule is the host side's proposal).
#pragma once
namespace m5 {
namespace lwords {
// A use of a step = (row, one of the row's ten experts). A LANE USE: the router's job found its w1 or its w2 place at a home when it translated (the card's own view of its table).
// Record word 11 of a row, in every step form: count | mask << 6 | (tag & 0xffff) << 16. count: halves of the row in no slot (0..20); mask: bit k = the row's k-th expert is a lane use.
// Word 10 stays the whole tag. The host takes a row when word 10 is the tag and the high half of word 11 its low 16 bits.
constexpr int REC_COUNT_BITS = 6, REC_MASK_BITS = 10;
constexpr unsigned rec_count(unsigned w11) { return w11 & 63u; }
constexpr unsigned rec_mask(unsigned w11) { return (w11 >> REC_COUNT_BITS) & 1023u; }
constexpr unsigned rec_tag16(unsigned w11) { return w11 >> 16; }
// Device words of a layer (XW = 12; 0..5 as before):
constexpr int XW_READY2 = 6;                              // the step's tag, written by the host LAST. A block of the w1 or the w2 job whose expert is a lane use waits for it, then reads XW_CARD
constexpr int XW_CARD = 7;                                // written by the host in front of XW_READY2, every time: 0: the lane's results stand in the sum's input, the block returns without
                                                          // a read or a store; 1: the card computes ALL lane uses of the layer itself from their homes (a use the lane refused; or no latents)
constexpr int XW_MASK = 8, XW_ANY = 9;                    // the router's job: one row's mask; the step's tag if the layer has a lane use
// The lane's results: 768 fp32 a use, copied by the host into the row's place of the sum's input (w2p + row x W2S + k x LAT), in front of XW_CARD and XW_READY2 on one stream.
// The row's latents for the host: steps of one row: Impl::xlat, bf16 [layer][LAT], on the grid, stored by the router's job in front of the record's row.
// PROPOSED, not agreed yet (0 switches it off on both sides): the link and the lane run side by side, so of many lane uses of one layer the card reads some itself at once, without the
// wait (they are then no lane uses: not in the mask). In the order of the layer's experts (one row: k; several rows: the list's entries), the lane uses numbered 0..m-1:
constexpr int KEEP_EVERY = 0;                             // 3: 148 / 167 tok/s against 132 / 155 with all on the lane (replay, three rows; the best split gives 150 / 168)
constexpr bool card_keeps(int rank, int m) { return KEEP_EVERY > 0 && m >= KEEP_EVERY && rank % KEEP_EVERY == KEEP_EVERY - 1; }
}  // namespace lwords
}  // namespace m5
