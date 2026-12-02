// Uses the project's original BCH.cpp; no replacement decoder or FE key scheme.
#include "BCH.hpp"
#include <algorithm>
#include <cstddef>

extern "C" int baseline_sketch(int t, const unsigned char* enrolled,
                          std::size_t n, unsigned char* helpers) noexcept {
    try {
        BCH bch(t);
        const auto width = bch.syndrome_storage_bytes();
        for (std::size_t i = 0; i < n; ++i) {
            BCH::Bytes bits(enrolled + 64*i, enrolled + 64*(i+1));
            const auto packed = bch.pack_syndromes(bch.compute_syndrome(bits));
            std::copy(packed.begin(), packed.end(), helpers + width*i);
        }
        return 0;
    } catch (...) { return -1; }
}

extern "C" int baseline_recover(int t, const unsigned char* queries,
                           const unsigned char* helpers, std::size_t n,
                           unsigned char* recovered, unsigned char* status) noexcept {
    try {
        BCH bch(t);
        const auto width = bch.syndrome_storage_bytes();
        for (std::size_t i = 0; i < n; ++i) {
            BCH::Bytes q(queries + 64*i, queries + 64*(i+1));
            BCH::Bytes h(helpers + width*i, helpers + width*(i+1));
            const auto r = bch.recover(q, bch.unpack_syndromes(h));
            status[i] = r.decoded() ? 1 : 0;
            std::fill(recovered + 64*i, recovered + 64*(i+1), 0);
            if (r.decoded()) std::copy(r.data.begin(), r.data.end(), recovered + 64*i);
        }
        return 0;
    } catch (...) { return -1; }
}
