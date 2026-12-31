#pragma once

// Host only. The caller supplies the live stream/capture probe and transpose
// launch so the same cache can be exercised with CPU tensors and no CUDA runtime.
#include <ATen/core/Tensor.h>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace jetfire::dx {

inline constexpr uint64_t kDefaultBytes = 384ULL << 20;
inline constexpr size_t kMaxEntries = 3;  // One gate/up/down working set per device.

// Read on each request for in-process A/B. Change the process environment
// only between quiescent runs. Zero and malformed limits disable caching.
inline uint64_t byte_limit() {
    const char* enabled = std::getenv("JETFIRE_DX_TRANSPOSE_CACHE");
    if (enabled && std::string_view(enabled) != "1") return 0;
    const char* raw = std::getenv("JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES");
    if (!raw) return kDefaultBytes;
    const char* end = raw + std::char_traits<char>::length(raw);
    uint64_t bytes = 0;
    const auto result = std::from_chars(raw, end, bytes);
    return result.ec == std::errc{} && result.ptr == end ? bytes : 0;
}

struct Stats {
    uint64_t hits = 0, misses = 0, bypasses = 0, evictions = 0;
    uint64_t bytes_live = 0, bytes_saved_est = 0;

    std::map<std::string, uint64_t> as_dict() const {
        return {{"hits", hits}, {"misses", misses}, {"bypasses", bypasses}, {"evictions", evictions},
                {"bytes_live", bytes_live}, {"bytes_saved_est", bytes_saved_est}};
    }
};

// Neither weak reference pins the original allocation. Storage identity guards
// allocator address reuse. Tensor identity also distinguishes frozen weights
// swapped through the same storage with independent but equal version numbers.
struct View {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> tensor;
    const void* data;
    int64_t offset, version;
    std::array<int64_t, 4> geometry;

    explicit View(const at::Tensor& t)
        : storage(t.storage().getWeakStorageImpl()), tensor(t.getIntrusivePtr()),
          data(t.data_ptr()), offset(t.storage_offset()), version(t._version()),
          geometry{t.size(0), t.size(1), t.stride(0), t.stride(1)} {}

    bool expired() const { return storage.expired() || tensor.expired(); }

    bool operator==(const View& other) const {
        return storage == other.storage && tensor == other.tensor && data == other.data &&
               offset == other.offset && version == other.version && geometry == other.geometry;
    }
};

struct Key {
    int device;
    const void* stream;  // cudaStream_t, including the null default stream
    unsigned long long stream_id;  // also reject recycled stream handles
    View codes, scales;
    int64_t n, k, np, kp;
    bool e8m0;
    int layout_tag;
    uint64_t bytes;

    bool expired() const { return codes.expired() || scales.expired(); }

    bool same_weight(const Key& other) const {
        return device == other.device && codes == other.codes && scales == other.scales &&
               n == other.n && k == other.k && np == other.np && kp == other.kp &&
               e8m0 == other.e8m0 && layout_tag == other.layout_tag && bytes == other.bytes;
    }

    bool same_stream(const Key& other) const {
        return stream == other.stream && stream_id == other.stream_id;
    }
};

// check_packed_layout guarantees a contiguous Kp x Np matrix and its
// 32x32 scale grid. The two outputs have exactly the same byte counts.
inline std::optional<Key> make_key(
    int device, const void* stream, std::optional<unsigned long long> stream_id,
    const at::Tensor& codes, const at::Tensor& scales, int64_t n, int64_t k,
    bool e8m0, int layout_tag
) {
    if (!stream_id || codes.is_inference() || scales.is_inference()) return std::nullopt;
    return Key{device, stream, *stream_id, View(codes), View(scales), n, k, codes.size(1), codes.size(0),
               e8m0, layout_tag, codes.nbytes() + scales.nbytes()};
}

using Transpose = std::pair<at::Tensor, at::Tensor>;

template <size_t MaxDevices>
class Cache {
    struct Entry {
        Key key;
        Transpose value;
    };

    using Entries = std::list<Entry>;

    struct Device {
        Entries lru;  // MRU first, at most three pairs
        Stats stats;
        uint64_t generation = 0;
        uint64_t limit = kDefaultBytes;

        void evict(typename Entries::iterator it, Entries& retired) {
            stats.bytes_live -= it->key.bytes;
            ++stats.evictions;
            retired.splice(retired.end(), lru, it);
        }

        void apply_limit(uint64_t bytes, Entries& retired) {
            if (limit == bytes) return;
            limit = bytes;
            ++generation;  // cancel fills even if the old limit is later restored
            while (stats.bytes_live > limit) evict(std::prev(lru.end()), retired);
        }
    };

    std::array<Device, MaxDevices> devices_;
    // Serialize only metadata so all-device stats/clear stay atomic. CUDA
    // probes, launches and last tensor releases can re-enter the allocator.
    std::mutex mutex_;

public:
    // The caller holds both source tensors through GEMM enqueue. Weak identity
    // comparisons never dereference an expired allocation. As with GEMM itself,
    // callers must order all writes, and clear after unversioned external writes.
    template <class Snapshot, class Launch>
    Transpose get_or_create(int device, Snapshot snapshot, Launch launch) {
        auto& d = devices_.at(device);
        const auto limit = byte_limit();
        auto key = limit ? snapshot() : std::nullopt;
        Entries retired;  // destroyed after the lock, including on a hit
        std::unique_lock lock(mutex_);
        auto run_unlocked = [&] {
            lock.unlock();
            retired.clear();  // free space before allocating the replacement
            return launch();
        };
        d.apply_limit(limit, retired);
        auto& s = d.stats;
        if (!key || key->expired() || key->device != device || !key->bytes || key->bytes > limit) {
            ++s.bypasses;
            return run_unlocked();
        }

        for (auto it = d.lru.begin(); it != d.lru.end();) {
            const auto& old = it->key;
            if (old.expired() ||
                (old.codes.tensor == key->codes.tensor && old.codes.version != key->codes.version) ||
                (old.scales.tensor == key->scales.tensor && old.scales.version != key->scales.version)) {
                d.evict(it++, retired);
            } else if (!old.same_weight(*key)) {
                ++it;
            } else if (!old.same_stream(*key)) {
                ++s.bypasses;
                return run_unlocked();
            } else {
                ++s.hits;
                s.bytes_saved_est += key->bytes;
                d.lru.splice(d.lru.begin(), d.lru, it);
                return it->value;  // strong references survive concurrent clear through GEMM enqueue
            }
        }

        ++s.misses;
        while (d.lru.size() >= kMaxEntries || s.bytes_live > limit - key->bytes) {
            d.evict(std::prev(d.lru.end()), retired);
        }
        const auto ticket = ++d.generation;
        auto value = run_unlocked();
        // Recheck capture, stream identity and both versions before publishing.
        const auto current_limit = byte_limit();
        const auto current = current_limit ? snapshot() : std::nullopt;
        std::lock_guard publish(mutex_);
        d.apply_limit(current_limit, retired);
        if (ticket == d.generation && current && !current->expired() &&
            key->same_stream(*current) && key->same_weight(*current)) {
            d.lru.push_front({std::move(*key), value});
            s.bytes_live += d.lru.front().key.bytes;
        }
        return value;
    }

    Stats stats(int device = -1) {
        std::lock_guard lock(mutex_);
        if (device != -1) return devices_.at(device).stats;
        Stats total;
        for (const auto& d : devices_) {
            total.hits += d.stats.hits;
            total.misses += d.stats.misses;
            total.bypasses += d.stats.bypasses;
            total.evictions += d.stats.evictions;
            total.bytes_live += d.stats.bytes_live;
            total.bytes_saved_est += d.stats.bytes_saved_est;
        }
        return total;
    }

    void clear(int device = -1) {
        Entries retired;
        std::lock_guard lock(mutex_);
        auto reset = [&](Device& d) {
            ++d.generation;
            retired.splice(retired.end(), d.lru);
            d.stats = {};
        };
        if (device == -1) {
            for (auto& d : devices_) reset(d);
        } else {
            reset(devices_.at(device));
        }
    }
};

}  // namespace jetfire::dx
