//! Microbenchmark for Issue #5: Fused paired gate+up + SwiGLU vs 2-kernel baseline.
//! Zero weight repacking — reads existing [7680, 1280] INT8 weights directly.
//!
//! Run with:
//!   cargo run --release --locked --manifest-path native/Cargo.toml --example bench_swiglu

use anyhow::Result;
use asr_metal::metal::{Buf, Gpu, Pipe};

#[repr(C)]
#[derive(Clone, Copy)]
struct LinParams {
    m: i32,
    k: i32,
    n: i32,
    _pad: i32,
}

const SWIGLU_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_numeric>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct LinParams {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t _pad;
};

// Baseline: existing nax_w8a8_64x64_bi (SWZ_G=4)
kernel void base_gu_64x64(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant LinParams& p [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    constexpr int TSM = 64;
    constexpr int TSN = 64;
    const int M = p.M, K = p.K, N = p.N;
    const int tiles_m = (M + TSM - 1) / TSM;
    const int tiles_n = (N + TSN - 1) / TSN;
    constexpr int SWZ_G = 4;
    const int grp_size = SWZ_G * tiles_n;
    const int grp = int(tgp) / grp_size;
    const int first_m = grp * SWZ_G;
    const int gm = min(SWZ_G, tiles_m - first_m);
    const int local = int(tgp) % grp_size;
    const int tile_m = first_m + (local % gm);
    const int tile_n = local / gm;
    const int m_off = tile_m * TSM;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    a_t_ tA((device int8_t*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    const bool full_m = (rows == TSM);
    if (full_m) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    } else {
        op.run(tA, tB, Dacc);
    }
    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0], r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if (r < rows) d *= SA[m_off + r];
        d += float(BIAS[n_off + c]);
        Dout[i] = static_cast<bfloat>(d);
    }
    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

// Baseline: existing fused_swiglu_quant_i8_3840
kernel void base_swiglu_quant(
    const device bfloat* GU [[buffer(0)]],
    device int8_t* Q [[buffer(1)]],
    device float* S [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int I = 3840, TG = 192, ITERS4 = 5;
    const device bfloat4* gr4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I));
    const device bfloat4* ur4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I) + I);
    device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * I);

    float4 vals[ITERS4];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 g = float4(gr4[idx]);
        float4 u = float4(ur4[idx]);
        float4 s = float4(static_cast<bfloat4>((g / (1.0f + metal::exp(-g))) * u));
        vals[j] = s;
        float4 av = fabs(s);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    threadgroup float sg_max[6];
    if (lane == 0) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), max(sg_max[4], sg_max[5]));
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) S[row] = sc;

    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
    }
}

// Candidate #5: Fused paired gate+up GEMM + SwiGLU epilogue (zero weight repacking!)
// Stores only 3840 BF16 values per frame instead of 7680.
template<int TSM, int TSN, int N_SGS>
kernel void fused_gu_swiglu_impl(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant LinParams& p [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    constexpr int I = 3840;
    const int M = p.M, K = p.K;
    const int tiles_m = (M + TSM - 1) / TSM;
    const int tiles_n = I / TSN;
    constexpr int SWZ_G = 4;
    const int grp_size = SWZ_G * tiles_n;
    const int grp = int(tgp) / grp_size;
    const int first_m = grp * SWZ_G;
    const int gm = min(SWZ_G, tiles_m - first_m);
    const int local = int(tgp) % grp_size;
    const int tile_m = first_m + (local % gm);
    const int tile_n = local / gm;
    const int m_off = tile_m * TSM;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<N_SGS>> op;

    a_t_ tA((device int8_t*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tBg((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    b_t_ tBu((device int8_t*)(B + int64_t(n_off + I) * K), extents_t(K, TSN), strides_t{1, K});

    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), int32_t>();
    auto Dg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), bfloat>();
    const bool full_m = (rows == TSM);

    // 1. Gate projection
    if (full_m) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tBg.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    } else {
        op.run(tA, tBg, Dacc);
    }
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0], r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if (r < rows) d *= SA[m_off + r];
        d += float(BIAS[n_off + c]);
        Dg[i] = static_cast<bfloat>(d);
    }

    // 2. Up projection (reusing tA hot in L1/L2) + SwiGLU in registers
    if (full_m) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tBu.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    } else {
        op.run(tA, tBu, Dacc);
    }
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0], r = idx[1];
        float u_f = float(Dacc[i]) * SW[n_off + I + c];
        if (r < rows) u_f *= SA[m_off + r];
        u_f += float(BIAS[n_off + I + c]);
        float g = float(Dg[i]);
        float u = float(static_cast<bfloat>(u_f));
        Dg[i] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
    }

    y_t_ tY(Y + int64_t(m_off) * I + n_off, extents_t(TSN, rows), strides_t{1, I});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dg.store(d);
    } else {
        Dg.store(tY);
    }
}

template [[host_name("fused_64x64_s4")]]
kernel void fused_gu_swiglu_impl<64, 64, 4>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, device bfloat*, constant LinParams&, uint);
template [[host_name("fused_64x64_s8")]]
kernel void fused_gu_swiglu_impl<64, 64, 8>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, device bfloat*, constant LinParams&, uint);
template [[host_name("fused_64x32_s4")]]
kernel void fused_gu_swiglu_impl<64, 32, 4>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, device bfloat*, constant LinParams&, uint);
template [[host_name("fused_32x64_s4")]]
kernel void fused_gu_swiglu_impl<32, 64, 4>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, device bfloat*, constant LinParams&, uint);

// Lean INT8 quant reading only 3840 BF16 values/frame (zero exp() calls!)
kernel void quant_i8_3840(
    const device bfloat* X [[buffer(0)]],
    device int8_t* Q [[buffer(1)]],
    device float* S [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int I = 3840, TG = 192, ITERS4 = 5;
    const device bfloat4* xr4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * I);
    device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * I);

    float4 vals[ITERS4];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 s = float4(xr4[idx]);
        vals[j] = s;
        float4 av = fabs(s);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    threadgroup float sg_max[6];
    if (lane == 0) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), max(sg_max[4], sg_max[5]));
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) S[row] = sc;

    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
    }
}
"#;

fn fill_i8(buf: &mut Buf, n: usize, seed: u64) {
    let mut s = seed;
    for x in buf.as_mut_slice::<i8>(n) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *x = ((s >> 56) as i8).wrapping_div(2);
    }
}
fn fill_f32(buf: &mut Buf, n: usize, scale: f32, seed: u64) {
    let mut s = seed;
    for x in buf.as_mut_slice::<f32>(n) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *x = (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * scale;
    }
}
fn fill_bf16(buf: &mut Buf, n: usize, scale: f32, seed: u64) {
    let mut s = seed;
    for x in buf.as_mut_slice::<u16>(n) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let f = (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * scale;
        *x = (f.to_bits() >> 16) as u16;
    }
}
fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run_pair(gpu: &Gpu, p1: &Pipe, g1: u32, t1: u32, p2: &Pipe, m: usize, a: &Buf, b: &Buf, sw: &Buf, sa: &Buf, bias: &Buf, gu: &Buf, q: &Buf, s: &Buf) -> Result<f64> {
    let lp = LinParams { m: m as i32, k: 1280, n: 7680, _pad: 0 };
    let mut cb = gpu.begin_cb(false)?;
    cb.set_pipeline(p1);
    cb.set_buf(0, a, 0)?; cb.set_buf(1, b, 0)?; cb.set_buf(2, sw, 0)?;
    cb.set_buf(3, sa, 0)?; cb.set_buf(4, bias, 0)?; cb.set_buf(5, gu, 0)?;
    cb.set_bytes(6, &lp)?;
    cb.dispatch((g1, 1, 1), (t1, 1, 1));
    cb.set_pipeline(p2);
    cb.set_buf(0, gu, 0)?; cb.set_buf(1, q, 0)?; cb.set_buf(2, s, 0)?;
    cb.dispatch((m as u32, 1, 1), (192, 1, 1));
    cb.commit()?.wait()
}

fn main() -> Result<()> {
    let gpu = Gpu::open()?;
    let lib = gpu.compile_library(SWIGLU_MSL, true)?;
    let max_m = 2600usize;
    let mut a = gpu.buffer((max_m * 1280) as u64)?;
    let mut b = gpu.buffer((7680 * 1280) as u64)?;
    let mut sw = gpu.buffer((7680 * 4) as u64)?;
    let mut sa = gpu.buffer((max_m * 4) as u64)?;
    let mut bias = gpu.buffer((7680 * 2) as u64)?;
    let gu = gpu.buffer((max_m * 7680 * 2) as u64)?;
    let q_ref = gpu.buffer((max_m * 3840) as u64)?;
    let s_ref = gpu.buffer((max_m * 4) as u64)?;
    let q_new = gpu.buffer((max_m * 3840) as u64)?;
    let s_new = gpu.buffer((max_m * 4) as u64)?;
    let _res = gpu.residency_set(&[&a, &b, &sw, &sa, &bias, &gu, &q_ref, &s_ref, &q_new, &s_new])?;

    fill_i8(&mut a, max_m * 1280, 11);
    fill_i8(&mut b, 7680 * 1280, 12);
    fill_f32(&mut sw, 7680, 0.01, 13);
    fill_f32(&mut sa, max_m, 0.01, 14);
    fill_bf16(&mut bias, 7680, 0.1, 15);

    let p_base = lib.pipeline("base_gu_64x64", &[])?;
    let p_bsw = lib.pipeline("base_swiglu_quant", &[])?;
    let p_q = lib.pipeline("quant_i8_3840", &[])?;
    let cands = [
        ("fused_64x64_s4", 64u32, 64u32, 128u32),
        ("fused_64x64_s8", 64, 64, 256),
        ("fused_64x32_s4", 64, 32, 128),
        ("fused_32x64_s4", 32, 64, 128),
    ];

    // Warm GPU clocks
    for _ in 0..20 {
        run_pair(&gpu, &p_base, (2555u32).div_ceil(64) * 120, 128, &p_bsw, 2555, &a, &b, &sw, &sa, &bias, &gu, &q_ref, &s_ref)?;
    }

    for &m in &[2555usize, 2581] {
        println!("\n=== Issue #5 Fused Gate/Up + SwiGLU (M={m}) ===");
        let g_base = (m as u32).div_ceil(64) * (7680 / 64);
        run_pair(&gpu, &p_base, g_base, 128, &p_bsw, m, &a, &b, &sw, &sa, &bias, &gu, &q_ref, &s_ref)?;
        let q_ref_h = q_ref.as_slice::<i8>(m * 3840).to_vec();
        let s_ref_h = s_ref.as_slice::<u32>(m).to_vec();
        let mut t_base = Vec::with_capacity(9);
        for _ in 0..9 {
            t_base.push(run_pair(&gpu, &p_base, g_base, 128, &p_bsw, m, &a, &b, &sw, &sa, &bias, &gu, &q_ref, &s_ref)?);
        }
        let bms = med(&mut t_base);
        println!("  {:18} {:7.3} ms  (1.00x)  REF", "base_64x64+swiglu", bms);

        for &(name, tsm, tsn, tg) in &cands {
            let p = lib.pipeline(name, &[])?;
            let g = (m as u32).div_ceil(tsm) * (3840 / tsn);
            run_pair(&gpu, &p, g, tg, &p_q, m, &a, &b, &sw, &sa, &bias, &gu, &q_new, &s_new)?;
            let exact = q_new.as_slice::<i8>(m * 3840) == q_ref_h.as_slice()
                     && s_new.as_slice::<u32>(m) == s_ref_h.as_slice();
            let mut ts = Vec::with_capacity(9);
            for _ in 0..9 {
                ts.push(run_pair(&gpu, &p, g, tg, &p_q, m, &a, &b, &sw, &sa, &bias, &gu, &q_new, &s_new)?);
            }
            let ms = med(&mut ts);
            println!("  {:18} {:7.3} ms  ({:.2}x)  {}", name, ms, bms / ms, if exact { "EXACT" } else { "DIFF" });
        }
    }
    Ok(())
}
