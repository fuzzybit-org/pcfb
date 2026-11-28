#pragma once

#include <cstdint>
#include <optional>

#include "pcfb_generated.h"

namespace pcfb {

/// The counts of true inputs, `low` to `high` inclusive, for which a counting op is true.
struct count_range {
    std::uint32_t low = 0;
    std::uint32_t high = 0;

    friend constexpr bool operator==(const count_range &, const count_range &) = default;
};

/// The range in which counting op `op` over `n` inputs (`inputs` plus `inverted_inputs`) is true (SPEC-v1.2 §3.1):
///
/// - `BITWISE_ATLEAST` k: [k, n]; `BITWISE_ATMOST` k: [0, k]; `BITWISE_EXACTLY` k: [k, k];
/// - `BITWISE_MAJORITY`: more than half, [floor(n / 2) + 1, n];
/// - `BITWISE_MINORITY`: not majority, [0, floor(n / 2)]. For even n, a tie is a minority.
///
/// `k` is `KofNArgs.k`, which MAJORITY and MINORITY do not take. nullopt for every other opcode.
[[nodiscard]] constexpr std::optional<count_range> count_bounds(const OpCode op, const std::uint32_t n,
                                                                const std::uint32_t k = 0) noexcept {
    switch (op) {
    case OpCode::BITWISE_ATLEAST:
        return count_range{k, n};
    case OpCode::BITWISE_ATMOST:
        return count_range{0, k};
    case OpCode::BITWISE_EXACTLY:
        return count_range{k, k};
    case OpCode::BITWISE_MAJORITY:
        return count_range{n / 2 + 1, n};
    case OpCode::BITWISE_MINORITY:
        return count_range{0, n / 2};
    default:
        return std::nullopt;
    }
}

} // namespace pcfb
