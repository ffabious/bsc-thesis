// CPU reference and rolling update for the same finite history of train transitions.
// The two modes share all candidate selection and tie-breaking operations.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int L = 50;
constexpr int K = 16;
constexpr int N = 100;
struct Vote {
    int32_t id;
    int32_t count;
    double mass;
    uint64_t positions;
    mutable double direct;
};
struct State {
    int64_t history = -1;
    std::array<int32_t, L> window{};
    std::vector<Vote> active;
};

struct Service {
    int mode;
    const int32_t *ids, *counts, *totals, *popular;
    const double* decay;
    std::vector<State> users;
    std::vector<int32_t> slot;
    std::vector<uint8_t> seen;
    std::vector<Vote> candidates;
    int64_t fresh = 0, shifts = 0, guards = 0, rescored = 0, scored = 0, largest = 0;
    Service(int n, int width, int method, const int32_t* neighbors, const int32_t* freq,
            const int32_t* total, const int32_t* pop, const double* b)
        : mode(method), ids(neighbors), counts(freq), totals(total), popular(pop), decay(b),
          users(method == 0 ? 1 : n), slot(width, -1), seen(width, 0) {
        candidates.reserve(L*K);
    }

    void source(State& state, int track, int d, int sign) {
        if (track < 2 || !totals[track]) return;
        const double weight = decay[d] / totals[track];
        const int offset = track * K;
        for (int j=0; j<K && ids[offset+j] >= 2; ++j) {
            const int id = ids[offset+j];
            auto& at = slot[id];
            if (at == -1) {
                if (sign < 0) throw std::logic_error("No state for expired track");
                at = static_cast<int>(state.active.size());
                state.active.push_back({id, 0, 0., 0, -1.});
            }
            auto& v = state.active[at];
            if (mode == 3 && sign > 0) v.positions |= uint64_t{1} << d;
            v.count += sign;
            if (v.count < 0) throw std::logic_error("Negative support");
            v.mass = v.count ? v.mass + sign * weight * counts[offset+j] : 0.;
        }
    }

    void rebuild(State& s, const int32_t* x) {
        s.active.clear();
        for (int d=0; d<L; ++d) source(s, x[L-1-d], d, 1);
    }

    void advance(State& s, const int32_t* x, int m) {
        for (size_t j=0; j<s.active.size(); ++j) {
            auto& v = s.active[j];
            slot[v.id] = static_cast<int>(j);
            v.mass *= decay[m];
            if (mode == 3) v.positions = (v.positions << m) & ((uint64_t{1} << L) - 1);
        }
        // The departed tracks would have reached distances L through L+m-1.
        for (int i=0; i<m; ++i) source(s, s.window[i], L+m-1-i, -1);
        for (int d=0; d<m; ++d) source(s, x[L-1-d], d, 1);
    }

    double canonical(const Vote& v, const int32_t* x) {
        // Summing in the reference order only matters for nearly tied scores.
        // Each bit identifies one contributing event in the current window.
        if (v.direct >= 0.) return v.direct;
        double sum = 0.;
        ++rescored;
        for (auto mask = v.positions; mask; mask &= mask-1) {
            const int d = __builtin_ctzll(mask);
            const int track = x[L-1-d];
            const int begin = track * K;
            const auto* match = std::find(ids + begin, ids + begin + K, v.id);
            if (match == ids + begin + K) throw std::logic_error("Invalid source position");
            sum += (decay[d] / totals[track]) * counts[match-ids];
        }
        v.direct = sum;
        return sum;
    }

    bool select(State& s, const int32_t* x, int32_t* out, bool inspect) {
        int n = 0;
        for (int i=L-1; i>=0; --i) {
            const int id = x[i];
            if (id >= 2 && !seen[id]) {
                out[n++] = id;
                seen[id] = 1;
            }
        }
        candidates.clear();
        size_t used = 0;
        for (const auto& v : s.active) {
            slot[v.id] = -1;
            if (v.count) {
                if (!seen[v.id]) candidates.push_back(v);
                s.active[used++] = v;
            }
        }
        s.active.resize(used);
        const size_t k = std::min<size_t>(candidates.size(), N-n+1);
        auto higher = [this, x](const Vote& a, const Vote& b) {
            double left = a.mass, right = b.mass;
            if (mode == 3 && std::abs(left-right) <= 1e-11) {
                left = canonical(a, x);
                right = canonical(b, x);
            }
            return left != right ? left > right : a.id < b.id;
        };
        if (k < candidates.size())
            std::nth_element(candidates.begin(), candidates.begin()+k, candidates.end(), higher);
        std::sort(candidates.begin(), candidates.begin()+k, higher);
        bool ambiguous = false;
        for (size_t j=0; j<k; ++j) {
            if (inspect && j) {
                const double gap = candidates[j-1].mass - candidates[j].mass;
                ambiguous |= gap > 0. && gap < 1e-11;
            }
            if (n < N) {
                out[n++] = candidates[j].id;
                seen[candidates[j].id] = 1;
            }
        }
        for (int i=0; n<N && i<N; ++i) {
            if (!seen[popular[i]]) out[n++] = popular[i];
        }
        if (n != N) throw std::logic_error("Short candidate list");
        for (int i=0; i<n; ++i) seen[out[i]] = 0;
        return ambiguous;
    }

    void step(int user, int64_t history, const int32_t* x, int32_t* out) {
        auto& s = users.at(mode == 0 ? 0 : user);
        const int64_t m = history - s.history;
        const bool update = mode && s.history >= 0 && m > 0 && m < L &&
            std::equal(x, x+L-m, s.window.begin()+m);
        if (update) {
            advance(s, x, static_cast<int>(m));
            shifts++;
        } else {
            rebuild(s, x);
            fresh++;
        }
        if (select(s, x, out, mode == 2 && update)) {
            ++guards;
            rebuild(s, x);
            select(s, x, out, false);
        }
        if (mode != 0) {
            std::copy(x, x+L, s.window.begin());
            s.history = history;
        }
        scored += s.active.size();
        largest = std::max<int64_t>(largest, s.active.size());
    }
};
}

extern "C" {
void* vote_create(int users, int width, int mode, const int32_t* ids, const int32_t* counts,
                  const int32_t* totals, const int32_t* popular, const double* decay) {
    return new Service(users, width, mode, ids, counts, totals, popular, decay);
}
int vote_steps(void* handle, const int32_t* users, const int64_t* history, const int32_t* windows,
               int begin, int end, int32_t* output) {
    try {
        auto& service = *static_cast<Service*>(handle);
        for (int i=begin; i<end; ++i)
            service.step(users[i], history[i], windows+i*L, output+i*N);
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}
void vote_stats(void* handle, int64_t* summary) {
    auto& service = *static_cast<Service*>(handle);
    summary[0] = service.fresh;
    summary[1] = service.shifts;
    summary[2] = service.guards;
    summary[3] = service.scored;
    summary[4] = service.largest;
    summary[5] = sizeof(Vote);
    summary[6] = sizeof(State);
    summary[8] = service.rescored;
    summary[7] = 0;
    for (const auto& s : service.users)
        if (s.history >= 0) summary[7] += sizeof(State) + sizeof(Vote)*s.active.capacity();
}
void vote_close(void* handle) {
    delete static_cast<Service*>(handle);
}
}
