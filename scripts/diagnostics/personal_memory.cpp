// Capacity-bounded memory ordered by time of the last write. No dynamic allocations.
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
constexpr int kWindow = 50;
constexpr int kList = 100;
constexpr int kTail = 16;
constexpr int kSlots = 256;
constexpr std::int32_t kMaxId = 1000000000;
using Id = std::int32_t;

struct Scratch {
    // At most 100 base IDs, 50 in-window IDs and one promoted item.
    Id keys[kSlots]{};
    bool protect[kSlots]{};

    unsigned locate(Id key) const {
        unsigned i = (static_cast<std::uint32_t>(key) * 2654435761u) >> 24;
        while (keys[i] && keys[i] != key) i = (i + 1) & (kSlots - 1);
        return i;
    }
    void add(Id key, bool save) {
        const auto i = locate(key);
        keys[i] = key;
        protect[i] = protect[i] || save;
    }
};

bool valid(const Id* state, int capacity) {
    return state && (capacity == 128 || capacity == 512) && state[1] >= 0 && state[1] <= capacity;
}
}  // namespace

// Layout: [last_id, used, source_0, next_0, ..., source_(used-1), next_(used-1)].
// Histories contain item IDs, base and result contain zero-based catalog columns.
extern "C" int revise_list(const Id* state, int capacity, const Id* history,
                           const Id* base, Id* out) {
    if (!valid(state, capacity) || !history || !base || !out || state[0] != history[kWindow-1]) return 1;
    Scratch table{};
    for (int i = 0; i < kWindow; ++i) {
        if (history[i] < 0 || history[i] > kMaxId) return 2;
        if (history[i] >= 2) table.add(history[i], true);
    }
    Id next = 0;
    const Id* pairs = state + 2;
    for (int j = state[1]-1; j >= 0; --j) {
        if (pairs[2*j] == state[0]) {
            next = pairs[2*j+1];
            break;
        }
    }
    if (next < 2 || table.keys[table.locate(next)]) next = 0;
    int pos = -1;
    for (int i = 0; i < kList; ++i) {
        if (base[i] < 0 || base[i] > kMaxId-2) return 3;
        Id item = base[i]+2;
        if (item == next) pos = i;
        table.add(item, i < 10);
    }
    const bool move = next && pos != 0 && pos != 1;
    if (move) table.add(next, true);
    Id extra[kTail];
    int added = 0;
    for (int j = state[1]-1; j >= 0 && added < kTail; --j) {
        const Id id = pairs[2*j];
        if (!table.keys[table.locate(id)]) extra[added++] = id-2;
    }
    bool omit[kList]{};
    int remove = added + (move && pos < 0);
    for (int i = kList-1; i >= 10 && remove; --i) {
        if (!table.protect[table.locate(base[i]+2)]) {
            omit[i] = true;
            --remove;
        }
    }
    if (remove) return 4;
    int size = 0;
    for (int i = 0; i < kList; ++i) {
        if (i == 1 && move) out[size++] = next-2;
        if (!omit[i] && !(move && i == pos)) out[size++] = base[i];
    }
    if (size+added != kList) return 5;
    std::copy(extra, extra+added, out+size);
    return 0;
}

extern "C" int observe_group(Id* state, int capacity, Id item) {
    if (!valid(state, capacity) || item < 0 || item > kMaxId) return 1;
    Id* pairs = state+2;
    const int used = state[1];
    if (state[0] >= 2 && item >= 2) {
        int position = used-1;
        while (position >= 0 && pairs[2*position] != state[0]) --position;
        if (position == -1 && used == capacity) position = 0;
        if (position >= 0) {
            const int tail = used-1-position;
            if (tail) std::memmove(pairs+2*position, pairs+2*position+2, 2*tail*sizeof(Id));
        } else {
            ++state[1];
        }
        pairs[2*state[1]-2] = state[0];
        pairs[2*state[1]-1] = item;
    }
    state[0] = item;
    return 0;
}
