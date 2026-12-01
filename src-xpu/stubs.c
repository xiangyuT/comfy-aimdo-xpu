#include "plat.h"

/* Linux links the shared compiler core. Windows retains the ordinary
 * allocator route until its compiler build and lifetime contract are ported. */
#if defined(_WIN32) || defined(_WIN64)
bool malloc_graph_alloc(CUdeviceptr *ptr, size_t size, CUstream stream, int *result) {
    return false;
}

bool malloc_graph_free(CUdeviceptr ptr, CUstream stream, int *result) {
    return false;
}

bool malloc_graph_sync_paused(void) {
    return false;
}

bool free_rogue(CUdeviceptr ptr, int *result) {
    return false;
}
#endif

#if !defined(_WIN32) && !defined(_WIN64)
bool aimdo_setup_hooks(void) {
    log(DEBUG, "%s: XPU keeps the native Torch allocator; no allocator hooks installed\n",
        __func__);
    return true;
}

void aimdo_teardown_hooks(void) {
}
#endif

int aimdo_xpu_current_device(void) {
    return g_devctx ? g_devctx->_device_id : -1;
}

uint64_t aimdo_xpu_recorded_usage(void) {
    return g_devctx ? total_vram_usage : 0;
}

bool aimdo_xpu_sample_pressure(int device, size_t size) {
    if (!set_devctx_for_device(device)) {
        return false;
    }
#if defined(_WIN32) || defined(_WIN64)
    /* Read-only. Safe to call while the driver is servicing an allocation,
     * unlike reclaim, which mutates Level Zero physical memory. */
    (void)aimdo_xpu_wddm_live_deficit(size >= ((size_t)1 << 30),
                                     NULL, NULL, NULL);
#else
    (void)size;
#endif
    return true;
}

bool aimdo_xpu_prepare_allocation(int device, size_t size) {
    if (!set_devctx_for_device(device)) {
        return false;
    }
#if defined(_WIN32) || defined(_WIN64)
    ssize_t deficit;

    /* This can run under PyTorch's allocator/UMF locks.  Re-entering Level
     * Zero virtual-memory management here is enough to destabilize WDDM even
     * though the lower driver allocation call has returned.  Record pressure
     * only; the next VBAR/model-owner boundary performs the actual unmap. */
    deficit = budget_deficit(size);
    log(VVERBOSE, "%s: device=%d size=%zuk recorded=%zuk deficit=%zdk\n", __func__,
        device, size / K, (size_t)total_vram_usage / K, deficit / (ssize_t)K);
    if (size) {
        vbars_request_reclaim(deficit);
    } else {
        vbars_request_pressure_recheck(deficit);
    }
#else
    if (!vbars_free_for_allocator(budget_deficit(size))) {
        return false;
    }
#endif
    return true;
}

bool aimdo_xpu_retry_allocation(int device, size_t size) {
    if (!set_devctx_for_device(device)) {
        return false;
    }
#if defined(_WIN32) || defined(_WIN64)
    /* Even the retry is still inside the allocator's call stack.  Force a
     * fresh pressure sample, but leave VBAR mutation to its owner. */
    aimdo_wddm_force_poll();
    vbars_request_reclaim((ssize_t)size);
#else
    if (!vbars_free_for_allocator((ssize_t)size)) {
        return false;
    }
#endif
    return true;
}

bool aimdo_xpu_allocation_deficit(int device, size_t size, int64_t *deficit) {
    if (!deficit || !set_devctx_for_device(device)) {
        return false;
    }
    *deficit = (int64_t)budget_deficit(size);
    return true;
}

#if defined(_WIN32) || defined(_WIN64)
bool aimdo_xpu_defer_allocation_reclaim(int device, int64_t deficit,
                                       bool recheck_budget) {
    if (!set_devctx_for_device(device)) {
        return false;
    }
    if (recheck_budget) {
        vbars_request_pressure_recheck((ssize_t)deficit);
    } else {
        vbars_request_reclaim((ssize_t)deficit);
    }
    return true;
}
#else
bool aimdo_xpu_evict_for_allocation(int device, int64_t deficit) {
    return set_devctx_for_device(device) &&
           (deficit <= 0 || vbars_free_for_allocator((ssize_t)deficit));
}
#endif

bool aimdo_xpu_account_allocation(int device, int64_t delta) {
    if (!set_devctx_for_device(device)) {
        return false;
    }
    if (delta >= 0) {
        aimdo_add_vram_usage(delta);
    } else {
        uint64_t released = 0 - (uint64_t)delta;
#if defined(_WIN32) || defined(_WIN64)
        uint64_t current = total_vram_usage;
        for (;;) {
            uint64_t remaining = released < current ? current - released : 0;
            uint64_t observed = (uint64_t)InterlockedCompareExchange64(
                (volatile LONG64 *)&g_devctx->_total_vram_usage,
                (LONG64)remaining, (LONG64)current);

            if (observed == current) {
                break;
            }
            current = observed;
        }
#else
        total_vram_usage = released < total_vram_usage
            ? total_vram_usage - released
            : 0;
#endif
    }
    return true;
}
