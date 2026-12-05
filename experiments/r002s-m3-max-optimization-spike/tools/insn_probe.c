// R002.S instruction capability probe: verify user-space execution of SDOT,
// SMMLA (I8MM), BF16 FMA (BF16), FP16 FMA (FP16), and FP64 FMA. Assembles with
// -march=armv8.4a+dotprod+i8mm+bf16+fp16 (M3 Max supports these per sysctl).
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
  // SDOT (dotprod)
  int8x16_t a8 = vdupq_n_s8(3), b8 = vdupq_n_s8(5);
  int32x4_t acc = vdupq_n_s32(1);
  acc = vdotq_s32(acc, a8, b8);
  // SMMLA (i8mm): int32 accum + 2x int8 inputs
  int32x4_t acc2 = vdupq_n_s32(7);
  int8x16_t a2 = vdupq_n_s8(2), b2 = vdupq_n_s8(9);
  acc2 = vmmlaq_s32(acc2, a2, b2);
  // BF16 FMA (bf16): bfloat16x8
  bfloat16x8_t xb = vdupq_n_bf16(1.5f), wb = vdupq_n_bf16(0.5f);
  float32x4_t bf_acc = vdupq_n_f32(1.0f);
  bf_acc = vbfmlalbq_f32(bf_acc, wb, xb);
  // FP16 FMA (fp16): float16x8 -> fp32 accumulate
  float16x8_t xh = vdupq_n_f16(1.5f), wh = vdupq_n_f16(0.5f);
  float32x4_t f_acc = vdupq_n_f32(1.0f);
  f_acc = vfmlalq_low_f16(f_acc, wh, xh);
  // FP64 FMA
  float64x2_t xd = vdupq_n_f64(1.5), wd = vdupq_n_f64(0.5);
  float64x2_t d_acc = vdupq_n_f64(1.0);
  d_acc = vfmaq_f64(d_acc, wd, xd);

  volatile uint32_t sink = 0;
  sink ^= (uint32_t)vgetq_lane_s32(acc, 0) ^ (uint32_t)vgetq_lane_s32(acc2, 0);
  sink ^= (uint32_t)vgetq_lane_f32(bf_acc, 0) ^ (uint32_t)vgetq_lane_f32(f_acc, 0);
  sink ^= (uint64_t)vgetq_lane_f64(d_acc, 0) & 0xFFFFFFFFu;
  printf("insn_probe OK sink=%u\n", sink);
  return 0;
}
