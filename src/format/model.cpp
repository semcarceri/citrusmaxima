#include "format/model.h"

#include <cstring>

namespace q4 {
namespace {

bool expect_dtype(const TensorView& tv, const char* dt, std::string& err) {
    if (tv.dtype != dt) {
        err = tv.name + ": expected dtype " + dt + ", got " + tv.dtype;
        return false;
    }
    return true;
}

bool expect_shape2(const TensorView& tv, int64_t d0, int64_t d1, std::string& err) {
    if (tv.shape.size() != 2 || tv.shape[0] != d0 || tv.shape[1] != d1) {
        err = tv.name + ": expected shape [" + std::to_string(d0) + "," + std::to_string(d1) + "]";
        return false;
    }
    return true;
}

bool expect_shape1(const TensorView& tv, int64_t d0, std::string& err) {
    if (tv.shape.size() != 1 || tv.shape[0] != d0) {
        err = tv.name + ": expected shape [" + std::to_string(d0) + "]";
        return false;
    }
    return true;
}

bool load_exl3_matrix(const SafetensorsCollection& ckpt, const std::string& prefix,
                      int exp_I, int exp_O, int exp_bits, Exl3MatrixHost& m, std::string& err) {
    bool ok = false;
    const TensorView& tv_t = ckpt.require(prefix + ".trellis", err, ok);
    if (!ok) return false;
    if (!expect_dtype(tv_t, "I16", err)) return false;
    const TensorView& tv_u = ckpt.require(prefix + ".suh", err, ok);
    if (!ok) return false;
    if (!expect_dtype(tv_u, "F16", err)) return false;
    const TensorView& tv_v = ckpt.require(prefix + ".svh", err, ok);
    if (!ok) return false;
    if (!expect_dtype(tv_v, "F16", err)) return false;
    const TensorView& tv_m = ckpt.require(prefix + ".mul1", err, ok);
    if (!ok) return false;
    if (!expect_dtype(tv_m, "I32", err)) return false;

    if (tv_t.shape.size() != 3) {
        err = tv_t.name + ": trellis must be 3-D";
        return false;
    }
    const int64_t ti = tv_t.shape[0], to = tv_t.shape[1], tw = tv_t.shape[2];
    if (ti * 16 != exp_I || to * 16 != exp_O || tw % 16 != 0) {
        err = tv_t.name + ": trellis shape does not match expected I/O/bits";
        return false;
    }
    const int bits = int(tw / 16);
    if (bits != exp_bits) {
        err = tv_t.name + ": expected " + std::to_string(exp_bits) + " bits, got " + std::to_string(bits);
        return false;
    }
    if (!expect_shape1(tv_u, exp_I, err)) return false;
    if (!expect_shape1(tv_v, exp_O, err)) return false;
    if (!(tv_m.shape.empty() || (tv_m.shape.size() == 1 && tv_m.shape[0] == 1))) {
        err = tv_m.name + ": mul1 marker must be scalar";
        return false;
    }
    int32_t marker = 0;
    std::memcpy(&marker, tv_m.data, 4);
    if (static_cast<uint32_t>(marker) != 0x83DCD12Du) {
        err = tv_m.name + ": unexpected mul1 marker (expected 0x83DCD12D)";
        return false;
    }
    m.trellis = reinterpret_cast<const uint16_t*>(tv_t.data);
    m.suh = reinterpret_cast<const uint16_t*>(tv_u.data);
    m.svh = reinterpret_cast<const uint16_t*>(tv_v.data);
    m.I = exp_I;
    m.O = exp_O;
    m.bits = bits;
    m.tile_words = 16 * bits;
    m.tensor_offset = int64_t(tv_t.data_begin);
    m.shard_slot = tv_t.shard_index;
    if ((tv_t.data_begin & 1ull) != 0 || (tv_u.data_begin & 1ull) != 0 || (tv_v.data_begin & 1ull) != 0) {
        err = prefix + ": unexpected misalignment in safetensors payload";
        return false;
    }
    return true;
}

bool load_hc(const SafetensorsCollection& ckpt, const std::string& prefix, HcHost& hc, std::string& err) {
    bool ok = false;
    const TensorView& down = ckpt.require(prefix + "input_mix_weight_down.weight", err, ok);
    if (!ok) return false;
    const TensorView& up = ckpt.require(prefix + "input_mix_weight_up.weight", err, ok);
    if (!ok) return false;
    const TensorView& inj = ckpt.require(prefix + "block_inject_weight.weight", err, ok);
    if (!ok) return false;
    const TensorView& norm = ckpt.require(prefix + "hc_norm.weight", err, ok);
    if (!ok) return false;
    if (!expect_dtype(down, "F16", err) || !expect_dtype(up, "F16", err) ||
        !expect_dtype(inj, "F16", err) || !expect_dtype(norm, "F16", err))
        return false;
    constexpr int HC = 4, E = 2048, R = 256;
    if (!expect_shape2(down, R, HC * E, err)) return false;
    if (!expect_shape2(up, HC * E, R, err)) return false;
    if (!expect_shape2(inj, HC, HC * E, err)) return false;
    if (!expect_shape1(norm, HC * E, err)) return false;
    hc.down = reinterpret_cast<const uint16_t*>(down.data);
    hc.up = reinterpret_cast<const uint16_t*>(up.data);
    hc.inject = reinterpret_cast<const uint16_t*>(inj.data);
    hc.norm = reinterpret_cast<const uint16_t*>(norm.data);
    hc.R = R;
    hc.E = E;
    hc.HC = HC;
    return true;
}

}  // namespace

bool load_layer0_model(const std::string& model_dir, Layer0Model& out, std::string& err) {
    if (!out.ckpt.open_dir(model_dir, err)) return false;
    const std::string base = "model.language_model.layers.0.";
    for (int e = 0; e < Layer0Model::kExperts; ++e) {
        out.experts[e].expert_id = e;
        const std::string ep = base + "mlp.experts." + std::to_string(e) + ".";
        if (!load_exl3_matrix(out.ckpt, ep + "gate_proj", 2048, 512, 4, out.experts[e].gate, err)) return false;
        if (!load_exl3_matrix(out.ckpt, ep + "up_proj", 2048, 512, 4, out.experts[e].up, err)) return false;
        if (!load_exl3_matrix(out.ckpt, ep + "down_proj", 512, 2048, 4, out.experts[e].down, err)) return false;
    }
    if (!load_hc(out.ckpt, base + "mlp_hyper_connection.", out.hc_mlp, err)) return false;
    if (!load_hc(out.ckpt, base + "attn_hyper_connection.", out.hc_attn, err)) return false;
    bool ok = false;
    const TensorView& router = out.ckpt.require(base + "mlp.gate.weight", err, ok);
    if (!ok) return false;
    if (!expect_dtype(router, "F16", err)) return false;
    if (!expect_shape2(router, 256, 2048, err)) return false;
    out.router = reinterpret_cast<const uint16_t*>(router.data);
    return true;
}

}  // namespace q4
