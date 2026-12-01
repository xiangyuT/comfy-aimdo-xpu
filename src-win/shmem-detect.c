#include "plat.h"
#include "aimdo-time.h"

#include <windows.h>
#include <dxgi1_4.h>
#include "dxcore_c.h"

#if defined(__HIP_PLATFORM_AMD__)
typedef union {
    struct {
        char name[256];
        char uuid[16];
        char luid[8];
    };
    void *ptr;
    unsigned long long ull;
    unsigned char bytes[4096];
} AimdoHipDeviceProp;
#endif

bool aimdo_wddm_init(CUdevice dev)
{
    int fail_code = 1;
    LUID cuda_luid;
    char adapter_name[256];
    IDXGIFactory4 *factory;
    IDXGIAdapter1 *adapter;
    UINT i;

    factory = NULL;
    adapter = NULL;
    adapter_name[0] = '\0';
    if (g_wddm_adapter) {
        g_wddm_adapter->lpVtbl->Release(g_wddm_adapter);
        g_wddm_adapter = NULL;
    }
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }

#if defined(__HIP_PLATFORM_AMD__)
    AimdoHipDeviceProp hip_props = {0};

    if (!g_device_get_properties ||
        !CHECK_CU(g_device_get_properties(hip_props.bytes, dev))) {
        goto fail;
    }
    memcpy(&cuda_luid, hip_props.luid, sizeof(cuda_luid));
#else
    unsigned int node_mask;
    if (!CHECK_CU(cuDeviceGetLuid((char *)&cuda_luid, &node_mask, dev))) {
#if defined(AIMDO_XPU)
        /* Keep AIMDO functional on older runtimes or drivers that do not
         * expose the SYCL/Level Zero device LUID properties. */
        log(INFO,
            "comfy-aimdo XPU WDDM LUID unavailable; using Level Zero memory pressure\n");
        return true;
#else
        goto fail;
#endif
    }
#endif

    fail_code++;

    {
        IDXCoreAdapterFactory *dxcore_factory = NULL;
        if (SUCCEEDED(DXCoreCreateAdapterFactory(&IID_IDXCoreAdapterFactory, (void **)&dxcore_factory))) {
            IDXCoreAdapter *d_adapter = NULL;
            if (SUCCEEDED(dxcore_factory->lpVtbl->GetAdapterByLuid(dxcore_factory, &cuda_luid, &IID_IDXCoreAdapter, (void **)&d_adapter))) {
                DXCoreAdapterMemoryBudgetNodeSegmentGroup nodeSegmentGroup = {0};
                DXCoreAdapterMemoryBudget test_budget = {0};
                nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_Local;

                if (SUCCEEDED(d_adapter->lpVtbl->QueryState(d_adapter, DXCoreAdapterState_AdapterMemoryBudget, sizeof(nodeSegmentGroup), &nodeSegmentGroup, sizeof(test_budget), &test_budget))) {
                    g_dxcore_adapter = d_adapter;
#if defined(AIMDO_XPU)
                    nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_NonLocal;
                    if (SUCCEEDED(d_adapter->lpVtbl->QueryState(
                            d_adapter, DXCoreAdapterState_AdapterMemoryBudget,
                            sizeof(nodeSegmentGroup), &nodeSegmentGroup,
                            sizeof(test_budget), &test_budget))) {
                        wddm_nonlocal_usage_baseline = test_budget.currentUsage;
                        g_devctx->_wddm_nonlocal_baseline_valid = true;
                    }
#endif
                    d_adapter->lpVtbl->GetProperty(d_adapter, DXCoreAdapterProperty_DriverDescription, sizeof(adapter_name), adapter_name);
                    adapter_name[sizeof(adapter_name) - 1] = '\0';
                    log(INFO,
                        "comfy-aimdo DXCore adapter match: %s runtime_luid=%08lx:%08lx\n",
                        adapter_name,
                        (unsigned long)(unsigned int)cuda_luid.HighPart,
                        (unsigned long)cuda_luid.LowPart);
                } else {
                    d_adapter->lpVtbl->Release(d_adapter);
                }
            }
            dxcore_factory->lpVtbl->Release(dxcore_factory);
        }
    }

    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory4, (void **)&factory))) {
        if (g_dxcore_adapter) return true;
        goto fail;
    }

    for (i = 0; factory->lpVtbl->EnumAdapters1(factory, i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        adapter->lpVtbl->GetDesc1(adapter, &desc);

        if (desc.AdapterLuid.LowPart == cuda_luid.LowPart &&
            desc.AdapterLuid.HighPart == cuda_luid.HighPart) {
            if (!WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, adapter_name,
                                     sizeof(adapter_name), NULL, NULL)) {
                strcpy(adapter_name, "<unknown>");
            }

            if (FAILED(adapter->lpVtbl->QueryInterface(adapter, &IID_IDXGIAdapter3, (void **)&g_wddm_adapter))) {
                adapter->lpVtbl->Release(adapter);
                break;
            }

            log(INFO,
                "comfy-aimdo WDDM adapter match: %s runtime_luid=%08lx:%08lx dxgi_luid=%08lx:%08lx\n",
                adapter_name,
                (unsigned long)(unsigned int)cuda_luid.HighPart,
                (unsigned long)cuda_luid.LowPart,
                (unsigned long)(unsigned int)desc.AdapterLuid.HighPart,
                (unsigned long)desc.AdapterLuid.LowPart);

#if defined(AIMDO_XPU)
            if (!g_devctx->_wddm_nonlocal_baseline_valid) {
                DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info;
                if (SUCCEEDED(g_wddm_adapter->lpVtbl->QueryVideoMemoryInfo(
                        g_wddm_adapter, 0,
                        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                        &nonlocal_info))) {
                    wddm_nonlocal_usage_baseline = nonlocal_info.CurrentUsage;
                    g_devctx->_wddm_nonlocal_baseline_valid = true;
                }
            }
#endif

            adapter->lpVtbl->Release(adapter);
            factory->lpVtbl->Release(factory);
            return true;
        }
        adapter->lpVtbl->Release(adapter);
    }

    if (factory) {
        factory->lpVtbl->Release(factory);
    }

    if (g_dxcore_adapter) {
        return true;
    }

fail:
    g_wddm_adapter = NULL;
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }
    log(WARNING, "comfy-aimdo WDDM init failed (%d). aimdo is blind to the driver sysmem fallback policy\n", fail_code);
    return false;
}

/* Apparently this is still too small for all common graphics VRAM spikes.
 * However we can't pad too much on the smaller cards, and its not the end
 * of the world if we page out a little bit because it will adapt and correct
 * quickly.
 */

/* FIXME: This should be 0 if sysmem fallback is disabled by the user */
#define WDDM_BUDGET_HEADROOM (512 * 1024 * 1024)
#define CUDA_BUDGET_HEADROOM (192 * 1024 * 1024)
#define NVML_BUDGET_HEADROOM (512 * 1024 * 1024)

#if defined(AIMDO_XPU)
/* Protect the sampled values as one snapshot. Never hold this lock while
 * querying the driver, waiting on queues or touching VBARs. */
static SRWLOCK wddm_budget_lock = SRWLOCK_INIT;

static bool wddm_trace_enabled(void)
{
    static volatile LONG enabled = -1;
    LONG cached = InterlockedCompareExchange(&enabled, -1, -1);

    if (cached < 0) {
        char value[2];
        cached = GetEnvironmentVariableA(
            "AIMDO_XPU_WDDM_TRACE", value, sizeof(value)) > 0 &&
            value[0] == '1';
        InterlockedExchange(&enabled, cached);
    }
    return cached != 0;
}

static uint64_t wddm_nonlocal_excess(uint64_t usage, uint64_t *baseline,
                                     bool *baseline_valid)
{
    if (!*baseline_valid) {
        *baseline = usage;
        *baseline_valid = true;
    }
    return usage > *baseline ? usage - *baseline : 0;
}
#endif

void aimdo_wddm_force_poll(void)
{
#if defined(AIMDO_XPU)
    AcquireSRWLockExclusive(&wddm_budget_lock);
#endif
    wddm_timestamp_last_check = 0;
#if defined(AIMDO_XPU)
    ReleaseSRWLockExclusive(&wddm_budget_lock);
#endif
}

static bool sample_budget_deficit(uint64_t recorded_usage, ssize_t reserve,
                                  uint64_t *nonlocal_baseline,
                                  bool *nonlocal_baseline_valid,
                                  ssize_t *sampled_deficit,
                                  const char **prevailing_deficit_method)
{
    DXGI_QUERY_VIDEO_MEMORY_INFO info;
    uint64_t effective_usage = recorded_usage;
    uint64_t effective_budget = vram_capacity;
    size_t free_vram = 0, total_vram = 0;
    bool budget_queried = false;
    bool used_nvml = false;
#if defined(AIMDO_XPU)
    DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info;
    uint64_t nonlocal_excess = 0;
    const bool nonlocal_baseline_available = *nonlocal_baseline_valid;
    bool nonlocal_queried = false;
#else
    (void)nonlocal_baseline;
    (void)nonlocal_baseline_valid;
#endif

    *prevailing_deficit_method = "Physical Capacity (Fallback)";

    if (g_dxcore_adapter) {
        DXCoreAdapterMemoryBudgetNodeSegmentGroup nodeSegmentGroup = {0};
        DXCoreAdapterMemoryBudget budget = {0};
        nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_Local;

        if (SUCCEEDED(g_dxcore_adapter->lpVtbl->QueryState(g_dxcore_adapter, DXCoreAdapterState_AdapterMemoryBudget, sizeof(nodeSegmentGroup), &nodeSegmentGroup, sizeof(budget), &budget))
#if defined(AIMDO_XPU)
            && budget.budget > 0
#endif
        ) {
            effective_budget = budget.budget;
#if defined(AIMDO_XPU)
            effective_usage = budget.currentUsage;
            nodeSegmentGroup.segmentGroup = DXCoreSegmentGroup_NonLocal;
            DXCoreAdapterMemoryBudget nonlocal_budget = {0};
            if (SUCCEEDED(g_dxcore_adapter->lpVtbl->QueryState(
                    g_dxcore_adapter, DXCoreAdapterState_AdapterMemoryBudget,
                    sizeof(nodeSegmentGroup), &nodeSegmentGroup,
                    sizeof(nonlocal_budget), &nonlocal_budget))) {
                nonlocal_queried = true;
                nonlocal_excess = wddm_nonlocal_excess(
                    nonlocal_budget.currentUsage, nonlocal_baseline,
                    nonlocal_baseline_valid);
            }
#endif
            *prevailing_deficit_method = "DXCore budget";
            budget_queried = true;
            log(DEBUG,
                "%s: DXCore budget=%zu MB usage=%zu MB reservation=%zu MB available=%zu MB\n",
                __func__, (size_t)(budget.budget / M), (size_t)(budget.currentUsage / M),
                (size_t)(budget.currentReservation / M),
                (size_t)(budget.availableForReservation / M));
        } else {
            log(WARNING, "comfy-aimdo DXCore VRAM query failed. Falling back to WDDM...\n");
        }
    }

    bool need_dxgi = !budget_queried;
#if defined(AIMDO_XPU)
    need_dxgi = need_dxgi || !nonlocal_queried;
#endif
    if (g_wddm_adapter && need_dxgi) {
        if (SUCCEEDED(g_wddm_adapter->lpVtbl->QueryVideoMemoryInfo(g_wddm_adapter, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))
#if defined(AIMDO_XPU)
            && info.Budget > 0
#endif
        ) {
            bool use_dxgi_local = !budget_queried;
#if defined(AIMDO_XPU)
            if (SUCCEEDED(g_wddm_adapter->lpVtbl->QueryVideoMemoryInfo(
                    g_wddm_adapter, 0,
                    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                    &nonlocal_info))) {
                nonlocal_queried = true;
                use_dxgi_local = true;
                nonlocal_excess = wddm_nonlocal_excess(
                    nonlocal_info.CurrentUsage, nonlocal_baseline,
                    nonlocal_baseline_valid);
                if (wddm_trace_enabled()) {
                    log(INFO,
                        "AIMDO XPU WDDM local_budget=%zu local_usage=%zu nonlocal_budget=%zu nonlocal_usage=%zu nonlocal_baseline=%zu recorded=%zu\n",
                        (size_t)info.Budget, (size_t)info.CurrentUsage,
                        (size_t)nonlocal_info.Budget,
                        (size_t)nonlocal_info.CurrentUsage,
                        (size_t)*nonlocal_baseline,
                        (size_t)recorded_usage);
                }
            }
#endif
            /* Keep a valid DXCore Local sample if DXGI is also incomplete.
             * DXGI CurrentUsage includes allocations outside AIMDO's ledger. */
            if (use_dxgi_local) {
                effective_usage = info.CurrentUsage;
                effective_budget = info.Budget;
                *prevailing_deficit_method = "WDDM budget";
                budget_queried = true;
                log(DEBUG,
                    "%s: WDDM budget=%zu MB usage=%zu MB recorded=%zu MB reservation=%zu MB available=%zu MB\n",
                    __func__, (size_t)(info.Budget / M), (size_t)(info.CurrentUsage / M),
                    (size_t)(recorded_usage / M),
                    (size_t)(info.CurrentReservation / M),
                    (size_t)(info.AvailableForReservation / M));
            }
        } else {
            log(WARNING, "comfy-aimdo DXGI VRAM query failed\n");
        }
    }

    /*
     * Enforce the configured reserve against WDDM's complete-process usage.
     *
     * Using only WDDM_BUDGET_HEADROOM here left the two pressure signals each
     * missing half the picture: this one has the right basis (CurrentUsage
     * includes SYCL, oneDNN and driver allocations) but only asked for a
     * 512 MiB margin, while deficit_simple applies the configured reserve to
     * AIMDO's own recorded usage, which undercounts by whatever those other
     * libraries hold. Enforcement therefore stopped at target plus that
     * undercount - a measured, reserve-independent 0.77-0.78 GiB - and a
     * later host-to-device copy failed with
     * ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY because VBAR physical pages cannot
     * be demoted to make room.
     */
    ssize_t wddm_headroom = MAX(reserve, (ssize_t)WDDM_BUDGET_HEADROOM);
    *sampled_deficit = (ssize_t)effective_usage + wddm_headroom -
                       (ssize_t)effective_budget;
#if defined(AIMDO_XPU)
    /* Runtime bookkeeping can move a small amount of memory into the
     * non-local segment without indicating device-memory fallback. Only
     * react once the excess clears the same 512 MiB safety margin used for
     * the local WDDM budget. */
    if (nonlocal_excess > WDDM_BUDGET_HEADROOM &&
        (ssize_t)nonlocal_excess > *sampled_deficit) {
        *sampled_deficit = (ssize_t)nonlocal_excess;
        *prevailing_deficit_method = "WDDM non-local usage";
    }
#endif

#if defined(AIMDO_CUDA)
    used_nvml = nvml_device && aimdo_nvml_memory_info(nvml_device, &free_vram, &total_vram);
#endif
    if (used_nvml || CHECK_CU(cuMemGetInfo(&free_vram, &total_vram))) {
        ssize_t headroom = used_nvml ? NVML_BUDGET_HEADROOM : CUDA_BUDGET_HEADROOM / 2;
        ssize_t deficit_cuda = headroom - (ssize_t)free_vram;

        log(DEBUG,
            "%s: device memory free=%zu MB total=%zu MB deficit_cuda=%zd MB\n",
            __func__, free_vram / M, total_vram / M, deficit_cuda / (ssize_t)M);

        if (deficit_cuda > *sampled_deficit) {
            *sampled_deficit = deficit_cuda;
            *prevailing_deficit_method = used_nvml ? "NVML (Windows)" : "cuMemGetInfo (Windows)";
        }
    }

    log(DEBUG, "%s: prevailing method %s\n", __func__, *prevailing_deficit_method);
#if defined(AIMDO_XPU)
    return budget_queried && nonlocal_queried && nonlocal_baseline_available;
#else
    return budget_queried;
#endif
}

#if defined(AIMDO_XPU)
static ssize_t wddm_live_deficit_once(bool force, const char **method,
                                       const char **sample_status,
                                       bool *fresh_budget, bool *usage_changed)
{
    const ssize_t reserve = (ssize_t)get_simple_vram_headroom();
    uint64_t now;
    uint64_t generation = 0;
    uint64_t recorded_usage;
    ssize_t uncertain_deficit = 0;
    const char *uncertain_method = NULL;
    const char *status = "cached";
    bool reliable = false;
    bool ledger_changed = false;

    AcquireSRWLockExclusive(&wddm_budget_lock);
    now = GET_TICK();
    if (force || !wddm_timestamp_last_check ||
        now - wddm_timestamp_last_check >= 2000) {
        wddm_timestamp_last_check = now;
        generation = ++g_devctx->_wddm_poll_generation;
        /* Read the release counters outside the interval delimited by the
         * byte reads. A release may be offset by an equal allocation or
         * may still be in flight when the query returns. */
        const LONG64 finished_before = InterlockedCompareExchange64(
            &g_devctx->_releases_finished, 0, 0);
        const uint64_t sampled_usage = total_vram_usage;
        uint64_t nonlocal_baseline = wddm_nonlocal_usage_baseline;
        bool nonlocal_baseline_valid = g_devctx->_wddm_nonlocal_baseline_valid;
        ssize_t sampled_deficit;
        const char *sampled_method;

        ReleaseSRWLockExclusive(&wddm_budget_lock);
        bool sample_reliable = sample_budget_deficit(
            sampled_usage, reserve, &nonlocal_baseline, &nonlocal_baseline_valid,
            &sampled_deficit, &sampled_method);
        AcquireSRWLockExclusive(&wddm_budget_lock);
        recorded_usage = total_vram_usage;
        const LONG64 started_after = InterlockedCompareExchange64(
            &g_devctx->_releases_started, 0, 0);

        if (generation < g_devctx->_wddm_published_generation) {
            /* Use the newer published snapshot for this decision as well. */
            status = "superseded";
            reliable = g_devctx->_wddm_budget_reliable;
        } else if (recorded_usage != sampled_usage ||
                   finished_before != started_after) {
            /* WDDM may already reflect this release. Keep the raw deficit
             * without subtracting the release again. Refresh on the next
             * call before pairing a sample with an AIMDO ledger baseline. */
            status = "usage_changed";
            ledger_changed = true;
            uncertain_deficit = sampled_deficit +
                (recorded_usage > sampled_usage
                    ? (ssize_t)(recorded_usage - sampled_usage) : 0);
            uncertain_method = sampled_method;
            if (generation == g_devctx->_wddm_poll_generation) {
                wddm_timestamp_last_check = 0;
            }
        } else {
            status = sample_reliable ? "fresh" : "fallback";
            reliable = sample_reliable;
            g_devctx->_wddm_published_generation = generation;
            g_devctx->_wddm_budget_method = sampled_method;
            g_devctx->_wddm_budget_reliable = sample_reliable;
            total_vram_last_check = sampled_usage;
            deficit_sync = sampled_deficit;
            wddm_nonlocal_usage_baseline = nonlocal_baseline;
            g_devctx->_wddm_nonlocal_baseline_valid = nonlocal_baseline_valid;
        }
    } else {
        recorded_usage = total_vram_usage;
    }

    const char *source = g_devctx->_wddm_budget_method;
    ssize_t sampled = deficit_sync + (ssize_t)recorded_usage -
                      (ssize_t)total_vram_last_check;
    ReleaseSRWLockExclusive(&wddm_budget_lock);

    if (!source) {
        source = "Physical Capacity (Fallback)";
        sampled = (ssize_t)recorded_usage +
                  MAX(reserve, (ssize_t)WDDM_BUDGET_HEADROOM) -
                  (ssize_t)vram_capacity;
        if (!generation) {
            status = "fallback";
        }
    }
    if (uncertain_method && uncertain_deficit > sampled) {
        source = uncertain_method;
        sampled = uncertain_deficit;
    }
    ssize_t simple = (ssize_t)recorded_usage + reserve - (ssize_t)vram_capacity;
    if (method) {
        *method = simple > sampled ? "simple" : source;
    }
    if (sample_status) {
        *sample_status = status;
    }
    if (fresh_budget) {
        *fresh_budget = reliable;
    }
    if (usage_changed) {
        *usage_changed = ledger_changed;
    }
    return MAX(simple, sampled) + (ssize_t)extra_vram_headroom;
}

ssize_t aimdo_xpu_wddm_live_deficit(bool force, const char **method,
                                    const char **sample_status,
                                    bool *fresh_budget) {
    return wddm_live_deficit_once(force, method, sample_status, fresh_budget, NULL);
}

ssize_t aimdo_xpu_owner_live_deficit(bool advisory, const char **method,
                                     const char **sample_status,
                                     bool *fresh_budget) {
    bool usage_changed;
    ssize_t live = wddm_live_deficit_once(
        advisory, method, sample_status, fresh_budget, &usage_changed);

    if (advisory && usage_changed) {
        log(DEBUG, "%s: device=%d rechecking WDDM budget after ledger change\n",
            __func__, g_devctx->_device_id);
        live = wddm_live_deficit_once(
            true, method, sample_status, fresh_budget, NULL);
    }
    return live;
}
#else
bool poll_budget_deficit(const char **prevailing_deficit_method)
{
    uint64_t now = GET_TICK();

    if (now - wddm_timestamp_last_check < 2000) {
        return true;
    }
    wddm_timestamp_last_check = now;
    total_vram_last_check = total_vram_usage;
    (void)sample_budget_deficit(total_vram_last_check, simple_vram_headroom,
                                NULL, NULL, &deficit_sync,
                                prevailing_deficit_method);
    return true;
}
#endif

void aimdo_wddm_cleanup(void)
{
    if (g_wddm_adapter) {
        g_wddm_adapter->lpVtbl->Release(g_wddm_adapter);
        g_wddm_adapter = NULL;
    }
    if (g_dxcore_adapter) {
        g_dxcore_adapter->lpVtbl->Release(g_dxcore_adapter);
        g_dxcore_adapter = NULL;
    }
}
