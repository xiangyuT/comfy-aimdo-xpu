#include "../src/windows-vbar-reclaim.h"

#include <assert.h>

#define MIB (INT64_C(1) << 20)

int main(void) {
    /* Cache release, ongoing pressure and the same live budget plus growth. */
    assert(deferred_vbar_reclaim_target(-64 * MIB, 288 * MIB, 0, true) == 0);
    assert(deferred_vbar_reclaim_target(64 * MIB, 288 * MIB, 0, true) == 64 * MIB);
    int64_t planned = budget_with_growth(-64 * MIB, 160 * MIB);
    assert(deferred_vbar_reclaim_target(planned, 288 * MIB, 0, true) == 96 * MIB);
    assert(deferred_vbar_reclaim_target(planned, 0, 0, false) == 96 * MIB);

    /* A real OOM floor survives a fresh healthy budget. When no fresh budget
     * is available, preserve the previous maximum of the two requests. */
    assert(deferred_vbar_reclaim_target(-MIB, 512 * MIB, 64 * MIB, true)
           == 64 * MIB);
    assert(deferred_vbar_reclaim_target(-MIB, 512 * MIB, 64 * MIB, false)
           == 512 * MIB);
    assert(deferred_vbar_reclaim_target(-MIB, 0, 64 * MIB, false) == 64 * MIB);
    assert(deferred_vbar_reclaim_target(96 * MIB, 0, 64 * MIB, false) == 96 * MIB);
    assert(budget_with_growth(INT64_MAX, 1) == INT64_MAX);
    return 0;
}
