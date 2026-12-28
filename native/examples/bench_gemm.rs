//! Reproducible M5 Max Metal 4 NAX GEMM microbenchmark for FastConformer shapes (Issue #4).
//!
//! Run with:
//!   cargo run --release --locked --manifest-path native/Cargo.toml --example bench_gemm
//!
//! Verifies:
//! 1. Raw INT32 accumulators against an independent CPU scalar oracle on odd M.
//! 2. Post-scaling BF16 outputs against the pinned 64x64 (W8A8) and 64x32 (W8A16) kernels.
//! 3. Median GPU time and effective TOPS/TFLOPS across real FastConformer shapes.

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

const BENCH_MSL: &str = r#"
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

// Generic dynamic_extent NAX linear kernel.
// TRAV: 0 = tile_m major (baseline), 1 = tile_n major, 2 = 2D swizzle (GROUP=4), 3 = 2D swizzle (GROUP=8)
template<typename A_T, typename D_T, int TSM, int TSN, int N_SGS, int TRAV, bool ACT_I8, bool HAS_BIAS, bool HAS_RES, bool RES_HALF, bool RAW_I32>
kernel void bench_dynk(
    const device A_T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    device int32_t* Y_I32 [[buffer(8)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tiles_n = (N + TSN - 1) / TSN;
    int tile_m, tile_n;
    if constexpr (TRAV == 0) {
        tile_m = int(tgp) % tiles_m;
        tile_n = int(tgp) / tiles_m;
    } else if constexpr (TRAV == 1) {
        tile_n = int(tgp) % tiles_n;
        tile_m = int(tgp) / tiles_n;
    } else if constexpr (TRAV == 2) {
        constexpr int G = 4;
        int grp_size = G * tiles_n;
        int grp = int(tgp) / grp_size;
        int first_m = grp * G;
        int gm = min(G, tiles_m - first_m);
        int local = int(tgp) % grp_size;
        tile_m = first_m + (local % gm);
        tile_n = local / gm;
    } else {
        constexpr int G = 8;
        int grp_size = G * tiles_n;
        int grp = int(tgp) / grp_size;
        int first_m = grp * G;
        int gm = min(G, tiles_m - first_m);
        int local = int(tgp) % grp_size;
        tile_m = first_m + (local % gm);
        tile_n = local / gm;
    }

    const int m_off = tile_m * TSM;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device A_T, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using yi_t_ = metal::tensor<device int32_t, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<N_SGS>> op;

    a_t_ tA((device A_T*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});

    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
    const bool full_m = (rows == TSM);
    if (full_m) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    } else {
        op.run(tA, tB, Dacc);
    }

    if constexpr (RAW_I32) {
        yi_t_ tYi(Y_I32 + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
        if (full_m) {
            auto d = tYi.template slice<TSN, TSM>(0, 0);
            Dacc.store(d);
        } else {
            Dacc.store(tYi);
        }
        return;
    }

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if constexpr (ACT_I8) {
            if (r < rows) d *= SA[m_off + r];
        }
        if constexpr (HAS_BIAS) {
            d += float(BIAS[n_off + c]);
        }
        if constexpr (HAS_RES) {
            if (r < rows) {
                if constexpr (RES_HALF) {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
                }
            }
        }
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

// Explicit K-loop NAX kernel (BK fixed, multiply_accumulate)
template<int TSM, int TSN, int BK, int N_SGS, int TRAV, bool HAS_BIAS, bool HAS_RES, bool RES_HALF>
kernel void bench_kloop(
    const device int8_t* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tiles_n = (N + TSN - 1) / TSN;
    int tile_m, tile_n;
    if constexpr (TRAV == 0) {
        tile_m = int(tgp) % tiles_m;
        tile_n = int(tgp) / tiles_m;
    } else if constexpr (TRAV == 2) {
        constexpr int G = 4;
        int grp_size = G * tiles_n;
        int grp = int(tgp) / grp_size;
        int first_m = grp * G;
        int gm = min(G, tiles_m - first_m);
        int local = int(tgp) % grp_size;
        tile_m = first_m + (local % gm);
        tile_n = local / gm;
    } else {
        constexpr int G = 8;
        int grp_size = G * tiles_n;
        int grp = int(tgp) / grp_size;
        int first_m = grp * G;
        int gm = min(G, tiles_m - first_m);
        int local = int(tgp) % grp_size;
        tile_m = first_m + (local % gm);
        tile_n = local / gm;
    }

    const int m_off = tile_m * TSM;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<N_SGS>> op;

    a_t_ tA((device int8_t*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<BK, TSM>(0, 0)),
        decltype(tB.template slice<BK, TSN>(0, 0)),
        int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0;

    const bool full_m = (rows == TSM);
    for (int k = 0; k < K; k += BK) {
        auto b = tB.template slice<BK, TSN>(k, 0);
        if (full_m) {
            auto a = tA.template slice<BK, TSM>(k, 0);
            op.run(a, b, Dacc);
        } else {
            a_t_ vA((device int8_t*)(A + int64_t(m_off) * K + k), extents_t(BK, rows), strides_t{1, K});
            op.run(vA, b, Dacc);
        }
    }

    auto Dout = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<BK, TSM>(0, 0)),
        decltype(tB.template slice<BK, TSN>(0, 0)),
        bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if (r < rows) d *= SA[m_off + r];
        if constexpr (HAS_BIAS) {
            d += float(BIAS[n_off + c]);
        }
        if constexpr (HAS_RES) {
            if (r < rows) {
                if constexpr (RES_HALF) {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
                }
            }
        }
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

// Raw INT32 oracle checks
#define DEF_RAW(NAME, TSM, TSN, SGS) \
template [[host_name(NAME)]] kernel void bench_dynk<int8_t, int32_t, TSM, TSN, SGS, 0, false, false, false, false, true>( \
    const device int8_t*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, device int32_t*, uint);

DEF_RAW("raw_64x64_s4",   64,  64, 4)
DEF_RAW("raw_128x64_s4", 128,  64, 4)
DEF_RAW("raw_64x128_s4",  64, 128, 4)
DEF_RAW("raw_128x64_s8", 128,  64, 8)
DEF_RAW("raw_64x128_s8",  64, 128, 8)
DEF_RAW("raw_128x128_s8",128, 128, 8)
DEF_RAW("raw_128x32_s4", 128,  32, 4)
DEF_RAW("raw_32x128_s4",  32, 128, 4)

// W8A8 (bias, no res) -> ff_gu, pw1
#define DEF_W8A8_BI(NAME, TSM, TSN, SGS, TRAV) \
template [[host_name(NAME)]] kernel void bench_dynk<int8_t, int32_t, TSM, TSN, SGS, TRAV, true, true, false, false, false>( \
    const device int8_t*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, device int32_t*, uint);

DEF_W8A8_BI("bi_64x64_s4_tm",   64,  64, 4, 0)
DEF_W8A8_BI("bi_64x64_s4_tn",   64,  64, 4, 1)
DEF_W8A8_BI("bi_64x64_s4_g4",   64,  64, 4, 2)
DEF_W8A8_BI("bi_64x64_s4_g8",   64,  64, 4, 3)
DEF_W8A8_BI("bi_128x64_s4_tm", 128,  64, 4, 0)
DEF_W8A8_BI("bi_128x64_s4_g4", 128,  64, 4, 2)
DEF_W8A8_BI("bi_128x64_s4_g8", 128,  64, 4, 3)
DEF_W8A8_BI("bi_64x128_s4_tm",  64, 128, 4, 0)
DEF_W8A8_BI("bi_64x128_s4_g4",  64, 128, 4, 2)
DEF_W8A8_BI("bi_64x128_s4_g8",  64, 128, 4, 3)
DEF_W8A8_BI("bi_128x64_s8_tm", 128,  64, 8, 0)
DEF_W8A8_BI("bi_64x128_s8_tm",  64, 128, 8, 0)
DEF_W8A8_BI("bi_128x128_s8_tm",128, 128, 8, 0)
DEF_W8A8_BI("bi_128x128_s8_g4",128, 128, 8, 2)
DEF_W8A8_BI("bi_128x32_s4_tm", 128,  32, 4, 0)
DEF_W8A8_BI("bi_32x128_s4_tm",  32, 128, 4, 0)

// W8A8 explicit K-loop (bias, no res)
#define DEF_KLOOP_BI(NAME, TSM, TSN, BK, SGS, TRAV) \
template [[host_name(NAME)]] kernel void bench_kloop<TSM, TSN, BK, SGS, TRAV, true, false, false>( \
    const device int8_t*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

DEF_KLOOP_BI("kl_64x64_k128_s4",   64,  64, 128, 4, 0)
DEF_KLOOP_BI("kl_64x64_k256_s4",   64,  64, 256, 4, 0)
DEF_KLOOP_BI("kl_128x64_k128_s4", 128,  64, 128, 4, 0)
DEF_KLOOP_BI("kl_128x64_k256_s4", 128,  64, 256, 4, 0)
DEF_KLOOP_BI("kl_64x128_k128_s4",  64, 128, 128, 4, 0)
DEF_KLOOP_BI("kl_64x128_k256_s4",  64, 128, 256, 4, 0)
DEF_KLOOP_BI("kl_128x128_k128_s8",128, 128, 128, 8, 0)

// W8A8 (bias + 0.5 res) -> ff_dn
#define DEF_W8A8_RH(NAME, TSM, TSN, SGS, TRAV) \
template [[host_name(NAME)]] kernel void bench_dynk<int8_t, int32_t, TSM, TSN, SGS, TRAV, true, true, true, true, false>( \
    const device int8_t*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, device int32_t*, uint);

DEF_W8A8_RH("rh_64x64_s4_tm",   64,  64, 4, 0)
DEF_W8A8_RH("rh_64x64_s4_tn",   64,  64, 4, 1)
DEF_W8A8_RH("rh_64x64_s4_g4",   64,  64, 4, 2)
DEF_W8A8_RH("rh_64x64_s4_g8",   64,  64, 4, 3)
DEF_W8A8_RH("rh_128x64_s4_tm", 128,  64, 4, 0)
DEF_W8A8_RH("rh_128x64_s4_g4", 128,  64, 4, 2)
DEF_W8A8_RH("rh_128x64_s4_g8", 128,  64, 4, 3)
DEF_W8A8_RH("rh_64x128_s4_tm",  64, 128, 4, 0)
DEF_W8A8_RH("rh_64x128_s4_g4",  64, 128, 4, 2)
DEF_W8A8_RH("rh_64x128_s4_g8",  64, 128, 4, 3)
DEF_W8A8_RH("rh_128x64_s8_tm", 128,  64, 8, 0)
DEF_W8A8_RH("rh_64x128_s8_tm",  64, 128, 8, 0)
DEF_W8A8_RH("rh_128x128_s8_tm",128, 128, 8, 0)
DEF_W8A8_RH("rh_128x128_s8_g4",128, 128, 8, 2)
DEF_W8A8_RH("rh_128x32_s4_tm", 128,  32, 4, 0)
DEF_W8A8_RH("rh_32x128_s4_tm",  32, 128, 4, 0)

#define DEF_KLOOP_RH(NAME, TSM, TSN, BK, SGS, TRAV) \
template [[host_name(NAME)]] kernel void bench_kloop<TSM, TSN, BK, SGS, TRAV, true, true, true>( \
    const device int8_t*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

DEF_KLOOP_RH("klrh_64x64_k128_s4",   64,  64, 128, 4, 0)
DEF_KLOOP_RH("klrh_64x64_k256_s4",   64,  64, 256, 4, 0)
DEF_KLOOP_RH("klrh_128x64_k256_s4", 128,  64, 256, 4, 0)
DEF_KLOOP_RH("klrh_64x128_k256_s4",  64, 128, 256, 4, 0)

// W8A16 (bias + 1.0 res) -> pw2
#define DEF_W8A16_R1(NAME, TSM, TSN, SGS, TRAV) \
template [[host_name(NAME)]] kernel void bench_dynk<bfloat, float, TSM, TSN, SGS, TRAV, false, true, true, false, false>( \
    const device bfloat*, const device int8_t*, const device float*, const device float*, \
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, device int32_t*, uint);

DEF_W8A16_R1("r1_64x32_s4_tm",   64,  32, 4, 0)
DEF_W8A16_R1("r1_64x64_s4_tm",   64,  64, 4, 0)
DEF_W8A16_R1("r1_64x64_s4_g4",   64,  64, 4, 2)
DEF_W8A16_R1("r1_128x64_s4_tm", 128,  64, 4, 0)
DEF_W8A16_R1("r1_64x128_s4_tm",  64, 128, 4, 0)
DEF_W8A16_R1("r1_128x64_s8_tm", 128,  64, 8, 0)
DEF_W8A16_R1("r1_64x128_s8_tm",  64, 128, 8, 0)
DEF_W8A16_R1("r1_128x128_s8_tm",128, 128, 8, 0)
"#;

#[derive(Clone, Copy)]
struct Cfg {
    name: &'static str,
    tsm: u32,
    tsn: u32,
    sgs: u32,
    kloop: bool,
}

fn fill_i8(buf: &mut Buf, n: usize, seed: u64) {
    let mut s = seed;
    let slice = buf.as_mut_slice::<i8>(n);
    for x in slice {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *x = ((s >> 56) as i8).wrapping_div(2);
    }
}

fn fill_f32(buf: &mut Buf, n: usize, scale: f32, seed: u64) {
    let mut s = seed;
    let slice = buf.as_mut_slice::<f32>(n);
    for x in slice {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *x = (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * scale;
    }
}

fn fill_bf16(buf: &mut Buf, n: usize, scale: f32, seed: u64) {
    let mut s = seed;
    let slice = buf.as_mut_slice::<u16>(n);
    for x in slice {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let f = (((s >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * scale;
        *x = (f.to_bits() >> 16) as u16;
    }
}

fn dispatch_cfg(
    gpu: &Gpu,
    pipe: &Pipe,
    cfg: &Cfg,
    m: usize,
    k: usize,
    n: usize,
    a: &Buf,
    b: &Buf,
    sw: &Buf,
    sa: &Buf,
    bias: &Buf,
    res: &Buf,
    y: &Buf,
    y_i32: Option<&Buf>,
) -> Result<f64> {
    let p = LinParams { m: m as i32, k: k as i32, n: n as i32, _pad: 0 };
    let tm = (m as u32).div_ceil(cfg.tsm);
    let tn = (n as u32).div_ceil(cfg.tsn);
    let mut cb = gpu.begin_cb(false)?;
    cb.set_pipeline(pipe);
    cb.set_buf(0, a, 0)?;
    cb.set_buf(1, b, 0)?;
    cb.set_buf(2, sw, 0)?;
    cb.set_buf(3, sa, 0)?;
    cb.set_buf(4, bias, 0)?;
    cb.set_buf(5, res, 0)?;
    cb.set_buf(6, y, 0)?;
    cb.set_bytes(7, &p)?;
    if let Some(yi) = y_i32 {
        cb.set_buf(8, yi, 0)?;
    } else if !cfg.kloop {
        cb.set_buf(8, y, 0)?;
    }
    cb.dispatch((tm * tn, 1, 1), (cfg.sgs * 32, 1, 1));
    cb.commit()?.wait()
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
}

fn main() -> Result<()> {
    let gpu = Gpu::open()?;
    let lib = gpu.compile_library(BENCH_MSL, true)?;

    let max_m = 2600usize;
    let max_k = 3840usize;
    let max_n = 7680usize;

    let mut a_i8 = gpu.buffer((max_m * max_k) as u64)?;
    let mut a_bf = gpu.buffer((max_m * max_k * 2) as u64)?;
    let mut b_i8 = gpu.buffer((max_n * max_k) as u64)?;
    let mut sw = gpu.buffer((max_n * 4) as u64)?;
    let mut sa = gpu.buffer((max_m * 4) as u64)?;
    let mut bias = gpu.buffer((max_n * 2) as u64)?;
    let mut res = gpu.buffer((max_m * 1280 * 2) as u64)?;
    let y_ref = gpu.buffer((max_m * max_n * 2) as u64)?;
    let y_cand = gpu.buffer((max_m * max_n * 2) as u64)?;
    let y_i32 = gpu.buffer((300 * 1280 * 4) as u64)?;
    let _res_set = gpu.residency_set(&[&a_i8, &a_bf, &b_i8, &sw, &sa, &bias, &res, &y_ref, &y_cand, &y_i32])?;

    fill_i8(&mut a_i8, max_m * max_k, 1);
    fill_bf16(&mut a_bf, max_m * max_k, 0.5, 2);
    fill_i8(&mut b_i8, max_n * max_k, 3);
    fill_f32(&mut sw, max_n, 0.01, 4);
    fill_f32(&mut sa, max_m, 0.01, 5);
    fill_bf16(&mut bias, max_n, 0.1, 6);
    fill_bf16(&mut res, max_m * 1280, 0.5, 7);

    // 1. Raw INT32 oracle checks on odd M values
    println!("=== 1. Raw INT32 Oracle Verification (K=1280, N=1280) ===");
    let raw_cfgs = [
        Cfg { name: "raw_64x64_s4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "raw_128x64_s4",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "raw_64x128_s4",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "raw_128x64_s8",  tsm: 128, tsn: 64,  sgs: 8, kloop: false },
        Cfg { name: "raw_64x128_s8",  tsm: 64,  tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "raw_128x128_s8", tsm: 128, tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "raw_128x32_s4",  tsm: 128, tsn: 32,  sgs: 4, kloop: false },
        Cfg { name: "raw_32x128_s4",  tsm: 32,  tsn: 128, sgs: 4, kloop: false },
    ];
    let a_host = a_i8.as_slice::<i8>(300 * 1280);
    let b_host = b_i8.as_slice::<i8>(1280 * 1280);
    for &m in &[65usize, 129, 257, 300] {
        let mut oracle = vec![0i32; m * 1280];
        for r in [0usize, 1, 31, 63, 64, m - 1] {
            for c in [0usize, 31, 63, 64, 127, 128, 1279] {
                let mut acc = 0i32;
                for k in 0..1280 {
                    acc += a_host[r * 1280 + k] as i32 * b_host[c * 1280 + k] as i32;
                }
                oracle[r * 1280 + c] = acc;
            }
        }
        for cfg in &raw_cfgs {
            let pipe = lib.pipeline(cfg.name, &[])?;
            y_i32.as_slice::<i32>(1);
            dispatch_cfg(&gpu, &pipe, cfg, m, 1280, 1280, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_cand, Some(&y_i32))?;
            let got = y_i32.as_slice::<i32>(m * 1280);
            let mut bad = 0usize;
            for r in [0usize, 1, 31, 63, 64, m - 1] {
                for c in [0usize, 31, 63, 64, 127, 128, 1279] {
                    if got[r * 1280 + c] != oracle[r * 1280 + c] {
                        bad += 1;
                    }
                }
            }
            if bad > 0 {
                println!("  FAIL {} M={}: {} mismatches", cfg.name, m, bad);
            }
        }
    }
    println!("  Raw INT32 oracle check complete.");

    // 2. Benchmark W8A8 bias shapes (ff_gu: K=1280 N=7680, pw1: K=1280 N=2560)
    let bi_cfgs = [
        Cfg { name: "bi_64x64_s4_tm",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_64x64_s4_tn",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_64x64_s4_g4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_64x64_s4_g8",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_128x64_s4_tm",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_128x64_s4_g4",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_128x64_s4_g8",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "bi_64x128_s4_tm",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "bi_64x128_s4_g4",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "bi_64x128_s4_g8",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "bi_128x64_s8_tm",  tsm: 128, tsn: 64,  sgs: 8, kloop: false },
        Cfg { name: "bi_64x128_s8_tm",  tsm: 64,  tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "bi_128x128_s8_tm", tsm: 128, tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "bi_128x128_s8_g4", tsm: 128, tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "bi_128x32_s4_tm",  tsm: 128, tsn: 32,  sgs: 4, kloop: false },
        Cfg { name: "bi_32x128_s4_tm",  tsm: 32,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "kl_64x64_k128_s4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "kl_64x64_k256_s4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "kl_128x64_k128_s4",  tsm: 128, tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "kl_128x64_k256_s4",  tsm: 128, tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "kl_64x128_k128_s4",  tsm: 64,  tsn: 128, sgs: 4, kloop: true },
        Cfg { name: "kl_64x128_k256_s4",  tsm: 64,  tsn: 128, sgs: 4, kloop: true },
        Cfg { name: "kl_128x128_k128_s8", tsm: 128, tsn: 128, sgs: 8, kloop: true },
    ];
    for &(label, k, n) in &[("ff_gu", 1280usize, 7680usize), ("qkv", 1280, 3840), ("pw1", 1280, 2560)] {
        for &m in &[2555usize, 2581] {
            println!("\n=== {} (M={}, K={}, N={}) W8A8 ===", label, m, k, n);
            let ref_pipe = lib.pipeline(bi_cfgs[0].name, &[])?;
            dispatch_cfg(&gpu, &ref_pipe, &bi_cfgs[0], m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_ref, None)?;
            let ref_bytes = y_ref.as_slice::<u16>(m * n).to_vec();
            let mut base_ms = 0.0f64;
            for (ci, cfg) in bi_cfgs.iter().enumerate() {
                let pipe = lib.pipeline(cfg.name, &[])?;
                // Warm + exact check
                dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?;
                let exact = y_cand.as_slice::<u16>(m * n) == ref_bytes.as_slice();
                let mut times = Vec::with_capacity(5);
                for _ in 0..5 {
                    times.push(dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?);
                }
                let ms = median(&mut times);
                if ci == 0 { base_ms = ms; }
                let tops = (2.0 * m as f64 * k as f64 * n as f64) / (ms * 1e9);
                println!("  {:20} {:7.3} ms  {:6.1} TOPS  {:5.2}x  {}", cfg.name, ms, tops, base_ms / ms, if exact { "EXACT" } else { "DIFF" });
            }
        }
    }

    // 3. Benchmark ff_dn (K=3840, N=1280, bias + 0.5 res)
    let rh_cfgs = [
        Cfg { name: "rh_64x64_s4_tm",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_64x64_s4_tn",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_64x64_s4_g4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_64x64_s4_g8",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_128x64_s4_tm",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_128x64_s4_g4",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_128x64_s4_g8",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "rh_64x128_s4_tm",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "rh_64x128_s4_g4",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "rh_64x128_s4_g8",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "rh_128x64_s8_tm",  tsm: 128, tsn: 64,  sgs: 8, kloop: false },
        Cfg { name: "rh_64x128_s8_tm",  tsm: 64,  tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "rh_128x128_s8_tm", tsm: 128, tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "rh_128x128_s8_g4", tsm: 128, tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "rh_128x32_s4_tm",  tsm: 128, tsn: 32,  sgs: 4, kloop: false },
        Cfg { name: "rh_32x128_s4_tm",  tsm: 32,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "klrh_64x64_k128_s4",  tsm: 64,  tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "klrh_64x64_k256_s4",  tsm: 64,  tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "klrh_128x64_k256_s4", tsm: 128, tsn: 64,  sgs: 4, kloop: true },
        Cfg { name: "klrh_64x128_k256_s4", tsm: 64,  tsn: 128, sgs: 4, kloop: true },
    ];
    for &m in &[2555usize, 2581] {
        let (k, n) = (3840usize, 1280usize);
        println!("\n=== ff_dn (M={}, K={}, N={}) W8A8+0.5res ===", m, k, n);
        let ref_pipe = lib.pipeline(rh_cfgs[0].name, &[])?;
        dispatch_cfg(&gpu, &ref_pipe, &rh_cfgs[0], m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_ref, None)?;
        let ref_bytes = y_ref.as_slice::<u16>(m * n).to_vec();
        let mut base_ms = 0.0f64;
        for (ci, cfg) in rh_cfgs.iter().enumerate() {
            let pipe = lib.pipeline(cfg.name, &[])?;
            dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?;
            let exact = y_cand.as_slice::<u16>(m * n) == ref_bytes.as_slice();
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                times.push(dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_i8, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?);
            }
            let ms = median(&mut times);
            if ci == 0 { base_ms = ms; }
            let tops = (2.0 * m as f64 * k as f64 * n as f64) / (ms * 1e9);
            println!("  {:20} {:7.3} ms  {:6.1} TOPS  {:5.2}x  {}", cfg.name, ms, tops, base_ms / ms, if exact { "EXACT" } else { "DIFF" });
        }
    }

    // 4. Benchmark pw2 W8A16 (K=1280, N=1280, bias + 1.0 res)
    let r1_cfgs = [
        Cfg { name: "r1_64x32_s4_tm",   tsm: 64,  tsn: 32,  sgs: 4, kloop: false },
        Cfg { name: "r1_64x64_s4_tm",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "r1_64x64_s4_g4",   tsm: 64,  tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "r1_128x64_s4_tm",  tsm: 128, tsn: 64,  sgs: 4, kloop: false },
        Cfg { name: "r1_64x128_s4_tm",  tsm: 64,  tsn: 128, sgs: 4, kloop: false },
        Cfg { name: "r1_128x64_s8_tm",  tsm: 128, tsn: 64,  sgs: 8, kloop: false },
        Cfg { name: "r1_64x128_s8_tm",  tsm: 64,  tsn: 128, sgs: 8, kloop: false },
        Cfg { name: "r1_128x128_s8_tm", tsm: 128, tsn: 128, sgs: 8, kloop: false },
    ];
    for &m in &[2555usize, 2581] {
        let (k, n) = (1280usize, 1280usize);
        println!("\n=== pw2 (M={}, K={}, N={}) W8A16+1.0res ===", m, k, n);
        let ref_pipe = lib.pipeline(r1_cfgs[0].name, &[])?;
        dispatch_cfg(&gpu, &ref_pipe, &r1_cfgs[0], m, k, n, &a_bf, &b_i8, &sw, &sa, &bias, &res, &y_ref, None)?;
        let ref_bytes = y_ref.as_slice::<u16>(m * n).to_vec();
        let mut base_ms = 0.0f64;
        for (ci, cfg) in r1_cfgs.iter().enumerate() {
            let pipe = lib.pipeline(cfg.name, &[])?;
            dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_bf, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?;
            let exact = y_cand.as_slice::<u16>(m * n) == ref_bytes.as_slice();
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                times.push(dispatch_cfg(&gpu, &pipe, cfg, m, k, n, &a_bf, &b_i8, &sw, &sa, &bias, &res, &y_cand, None)?);
            }
            let ms = median(&mut times);
            if ci == 0 { base_ms = ms; }
            let tops = (2.0 * m as f64 * k as f64 * n as f64) / (ms * 1e9);
            println!("  {:20} {:7.3} ms  {:6.1} TOPS  {:5.2}x  {}", cfg.name, ms, tops, base_ms / ms, if exact { "EXACT" } else { "DIFF" });
        }
    }
    Ok(())
}
