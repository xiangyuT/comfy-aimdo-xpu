#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline int64_t budget_with_growth(int64_t live, size_t growth) {
    if (growth > INT64_MAX || live > INT64_MAX - (int64_t)growth) {
        return INT64_MAX;
    }
    return live + (int64_t)growth;
}

static inline int64_t deferred_vbar_reclaim_target(int64_t planned,
                                                  int64_t advisory,
                                                  int64_t floor,
                                                  bool fresh_budget) {
    int64_t target = planned > 0 ? planned : 0;

    if (floor > target) {
        target = floor;
    }
    if (!fresh_budget && advisory > target) {
        target = advisory;
    }
    return target;
}
