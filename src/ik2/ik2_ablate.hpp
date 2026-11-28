// src/ik2/ik2_ablate.hpp - maya-ik2's --ablate loader: supports both standard single-direction control-vector GGUFs
// (direction.N F32 [dim], loaded via mm3::ablate::load) and multi-direction / per-layer / per-visit GGUF banks
// (general.architecture "controlvector", F32 tensor "directions" of shape [dim] / [dim, K] / [dim, K, P]).
//
// Metadata for multi-direction banks:
//   maya.ablate.scope : "shared" (P=1) | "layer" (P=n_layer) | "visit" (P=n_visit) | "visit_both" (P=2*n_visit)
//                       (default inferred from P)
//   maya.ablate.site  : "writes"      (project attn & MoE writes before +res, post_add=false)
//                     | "writes_moe"  (project MoE writes before +res, post_add=false)
//                     | "stream_both" (project full post-attn & post-MoE streams after +res, post_add=true)
//                     | "stream_moe"  (project full post-MoE stream after +res, post_add=true)
//                       (default: "stream_both" for visit_both, "stream_moe" for P>1, "writes" for P=1)
//   maya.ablate.scale : F32 > 0 (default 1.0; overridden by --ablate-scale F)
//
// Points whose K*dim values are all zero are marked unsteered and skipped at runtime with zero kernel launches.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../mm3/mm3_ablate.hpp"

namespace ik2::ablate {

enum class Scope { kShared = 0, kLayer = 1, kVisit = 2, kVisitBoth = 3 };
enum class Site { kWrites = 0, kWritesMoe = 1, kStreamBoth = 2, kStreamMoe = 3 };

struct Bank {
    Scope scope = Scope::kShared;
    Site site = Site::kWrites;
    int n_points = 1;
    int K = 1;
    int dim = 0;
    float scale = 1.0f;
    std::vector<float> dirs;       // [n_points * K * dim] F32
    std::vector<uint8_t> steered;  // [n_points] 1 if point has at least one non-zero direction
    std::string what;

    bool post_add() const { return site == Site::kStreamBoth || site == Site::kStreamMoe; }
    bool site_matches(bool is_moe) const {
        if (site == Site::kWritesMoe || site == Site::kStreamMoe) return is_moe;
        return true;
    }
    int point_index(int vis, int layer, bool is_moe) const {
        switch (scope) {
        case Scope::kShared: return 0;
        case Scope::kLayer: return layer;
        case Scope::kVisit: return vis;
        case Scope::kVisitBoth: return 2 * vis + (is_moe ? 1 : 0);
        }
        return 0;
    }
    bool point_steered(int vis, int layer, bool is_moe) const {
        if (!site_matches(is_moe)) return false;
        const int p = point_index(vis, layer, is_moe);
        return p >= 0 && p < n_points && steered[(size_t) p] != 0;
    }
};

inline bool load(const std::string& path, int layer_arg, int dim, int n_layer, int n_visit, float scale_override,
                 Bank& out, std::string& err) {
    out = Bank{};
    out.dim = dim;
    bool has_bank = false;
    try {
        maya::GgufFile g(path);
        has_bank = g.find("directions") != nullptr;
        if (has_bank) {
            const maya::MetaValue* arch = g.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector (general.architecture " + (arch ? "\"" + arch->s + "\"" : "missing") +
                      ")";
                return false;
            }
            if (const maya::MetaValue* a = g.get("general.alignment")) {
                if (a->u != 0 && (a->u > (1ull << 20) || (a->u & (a->u - 1)) != 0)) {
                    err = path + ": general.alignment " + std::to_string(a->u) + " is not a power of two up to 2^20";
                    return false;
                }
            }
            const maya::TensorInfo* t = g.find("directions");
            if (t->type != 0) {
                err = path + ": directions is not F32";
                return false;
            }
            if (t->shape.empty() || t->shape.size() > 3) {
                err = path + ": directions must be 1D [dim], 2D [dim, K] or 3D [dim, K, P]";
                return false;
            }
            if (t->shape[0] != (uint64_t) dim) {
                err = path + ": directions dim " + std::to_string(t->shape[0]) + ", expected " + std::to_string(dim);
                return false;
            }
            const uint64_t K = t->shape.size() >= 2 ? t->shape[1] : 1;
            const uint64_t P = t->shape.size() >= 3 ? t->shape[2] : 1;
            if (K < 1 || K > 16 || P < 1 || P > 4096) {
                err = path + ": directions shape has invalid K=" + std::to_string(K) + " or P=" + std::to_string(P);
                return false;
            }
            const uint64_t total = (uint64_t) dim * K * P;
            const uint64_t bytes = total * sizeof(float);
            const uint64_t fsz = g.file_size(), ds = g.data_start();
            if (ds > fsz || t->offset > fsz - ds || bytes > fsz - ds - t->offset) {
                err = path + ": directions lies outside the file";
                return false;
            }

            std::string scope_s;
            if (const maya::MetaValue* sv = g.get("maya.ablate.scope"); sv && sv->type == maya::MetaType::STRING)
                scope_s = sv->s;
            if (scope_s.empty()) {
                if (P == 1) scope_s = "shared";
                else if (P == (uint64_t) n_visit) scope_s = "visit";
                else if (P == (uint64_t) n_layer) scope_s = "layer";
                else if (P == (uint64_t) (2 * n_visit)) scope_s = "visit_both";
                else {
                    err = path + ": directions has P=" + std::to_string(P) + " points (expected 1, " +
                          std::to_string(n_layer) + ", " + std::to_string(n_visit) + " or " +
                          std::to_string(2 * n_visit) + ")";
                    return false;
                }
            }
            if (scope_s == "shared") {
                if (P != 1) { err = path + ": scope=shared requires P=1, got " + std::to_string(P); return false; }
                out.scope = Scope::kShared;
            } else if (scope_s == "layer") {
                if (P != (uint64_t) n_layer) {
                    err = path + ": scope=layer requires P=" + std::to_string(n_layer) + ", got " + std::to_string(P);
                    return false;
                }
                out.scope = Scope::kLayer;
            } else if (scope_s == "visit") {
                if (P != (uint64_t) n_visit) {
                    err = path + ": scope=visit requires P=" + std::to_string(n_visit) + ", got " + std::to_string(P);
                    return false;
                }
                out.scope = Scope::kVisit;
            } else if (scope_s == "visit_both") {
                if (P != (uint64_t) (2 * n_visit)) {
                    err = path + ": scope=visit_both requires P=" + std::to_string(2 * n_visit) + ", got " +
                          std::to_string(P);
                    return false;
                }
                out.scope = Scope::kVisitBoth;
            } else {
                err = path + ": unknown maya.ablate.scope \"" + scope_s + "\"";
                return false;
            }

            std::string site_s;
            if (const maya::MetaValue* st = g.get("maya.ablate.site"); st && st->type == maya::MetaType::STRING)
                site_s = st->s;
            if (site_s.empty())
                site_s = out.scope == Scope::kVisitBoth ? "stream_both" : (P > 1 ? "stream_moe" : "writes");
            if (site_s == "writes") out.site = Site::kWrites;
            else if (site_s == "writes_moe") out.site = Site::kWritesMoe;
            else if (site_s == "stream_both") out.site = Site::kStreamBoth;
            else if (site_s == "stream_moe") out.site = Site::kStreamMoe;
            else {
                err = path + ": unknown maya.ablate.site \"" + site_s + "\"";
                return false;
            }
            if (out.scope == Scope::kVisitBoth && (out.site == Site::kWritesMoe || out.site == Site::kStreamMoe)) {
                err = path + ": scope=visit_both requires site=writes or site=stream_both";
                return false;
            }

            float sc = scale_override;
            if (sc == 0.0f) {
                double s = 1.0;
                if (!maya::ds4::ablate::meta_pos(g, path, "maya.ablate.scale", s, err)) return false;
                sc = (float) s;
            }
            if (!std::isfinite(sc) || !(sc > 0.0f)) {
                err = path + ": ablation scale is not a positive finite number";
                return false;
            }

            out.n_points = (int) P;
            out.K = (int) K;
            out.scale = sc;
            out.dirs.resize((size_t) total);
            std::memcpy(out.dirs.data(), g.tensor_data(*t), (size_t) bytes);
            for (float v : out.dirs) {
                if (!std::isfinite(v)) {
                    err = path + ": directions contains NaN or Inf";
                    return false;
                }
            }

            out.steered.assign((size_t) P, 0);
            int n_steered = 0;
            for (int p = 0; p < out.n_points; ++p) {
                bool any = false;
                for (int k = 0; k < out.K; ++k) {
                    float* row = out.dirs.data() + ((size_t) p * out.K + k) * dim;
                    double ss = 0.0;
                    for (int e = 0; e < dim; ++e) ss += (double) row[e] * row[e];
                    if (ss > 0.0) {
                        const double inv = 1.0 / std::sqrt(ss);
                        if (!std::isfinite(inv)) {
                            err = path + ": directions point " + std::to_string(p) + " dir " + std::to_string(k) +
                                  " has tiny non-zero norm";
                            return false;
                        }
                        for (int e = 0; e < dim; ++e) row[e] = (float) ((double) row[e] * inv);
                        any = true;
                    }
                }
                if (any) out.steered[(size_t) p] = 1, ++n_steered;
            }
            if (n_steered == 0) {
                err = path + ": directions is all zeros";
                return false;
            }
            char buf[160];
            std::snprintf(buf, sizeof buf, " (%s, %s, %d/%d points, K=%d, scale %.3g)", scope_s.c_str(), site_s.c_str(),
                          n_steered, out.n_points, out.K, out.scale);
            out.what = "abliteration: " + path + buf;
            return true;
        }
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }

    // Fallback: standard single-direction control-vector GGUF (direction.N)
    out.scale = scale_override;
    if (!::mm3::ablate::load(path, layer_arg, dim, out.scale, out.dirs, out.what, err, "maya-ik2")) return false;
    out.scope = Scope::kShared;
    out.site = Site::kWrites;
    out.n_points = 1;
    out.K = 1;
    out.steered.assign(1, 1);
    return true;
}

}  // namespace ik2::ablate
