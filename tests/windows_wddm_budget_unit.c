/* Exercise the real sampler with scripted DXCore and DXGI results. */
#include "../src-win/shmem-detect.c"

#define MIB (INT64_C(1) << 20)

_Thread_local AimdoContext *g_devctx;
AimdoCudaDispatch g_cuda;
int log_level;
uint64_t log_shot_counter;

static AimdoContext device;
static uint64_t dxcore_usage;
static uint64_t dxgi_usage;
static bool dxcore_nonlocal_available;
static bool dxgi_nonlocal_available;
static unsigned dxcore_local_queries;
static unsigned dxgi_local_queries;
static unsigned dxgi_nonlocal_queries;
static void (*during_dxcore_local)(void);

SHARED_EXPORT
int64_t get_simple_vram_headroom(void) {
    return 64 * MIB;
}

void aimdo_log(int level, const char *file, int line, const char *format, ...) {
    (void)level;
    (void)file;
    (void)line;
    (void)format;
}

static CUresult CUDAAPI fake_memory_info(size_t *free_bytes, size_t *total_bytes) {
    *free_bytes = 8 * 1024 * MIB;
    *total_bytes = 16 * 1024 * MIB;
    return CUDA_SUCCESS;
}

static HRESULT STDMETHODCALLTYPE fake_dxcore_query(
    IDXCoreAdapter *adapter, DXCoreAdapterState state, size_t input_size,
    const void *input, size_t output_size, void *output) {
    const DXCoreAdapterMemoryBudgetNodeSegmentGroup *segment = input;
    DXCoreAdapterMemoryBudget *budget = output;
    (void)adapter;
    (void)state;
    (void)input_size;
    (void)output_size;

    if (segment->segmentGroup == DXCoreSegmentGroup_NonLocal) {
        budget->currentUsage = 0;
        return dxcore_nonlocal_available ? S_OK : E_FAIL;
    }
    ++dxcore_local_queries;
    budget->budget = 2048 * MIB;
    budget->currentUsage = dxcore_usage;
    if (during_dxcore_local) {
        void (*interleave)(void) = during_dxcore_local;
        during_dxcore_local = NULL;
        interleave();
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE fake_dxgi_query(
    IDXGIAdapter3 *adapter, UINT node, DXGI_MEMORY_SEGMENT_GROUP segment,
    DXGI_QUERY_VIDEO_MEMORY_INFO *info) {
    (void)adapter;
    (void)node;
    memset(info, 0, sizeof(*info));

    if (segment == DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL) {
        ++dxgi_nonlocal_queries;
        return dxgi_nonlocal_available ? S_OK : E_FAIL;
    }
    ++dxgi_local_queries;
    info->Budget = 2048 * MIB;
    info->CurrentUsage = dxgi_usage;
    return S_OK;
}

static IDXCoreAdapterVtbl dxcore_vtable = { .QueryState = fake_dxcore_query };
static IDXGIAdapter3Vtbl dxgi_vtable = { .QueryVideoMemoryInfo = fake_dxgi_query };
static IDXCoreAdapter dxcore_adapter = { &dxcore_vtable };
static IDXGIAdapter3 dxgi_adapter = { &dxgi_vtable };

static void reset(void) {
    memset(&device, 0, sizeof(device));
    set_devctx(&device);
    device._vram_capacity = 16 * 1024 * MIB;
    device._total_vram_usage = 1024 * MIB;
    device._wddm_nonlocal_baseline_valid = true;
    dxcore_vtable.QueryState = fake_dxcore_query;
    g_dxcore_adapter = &dxcore_adapter;
    g_wddm_adapter = &dxgi_adapter;
    cuMemGetInfo = fake_memory_info;
    dxcore_usage = 1600 * MIB; /* 64 MiB deficit after the WDDM reserve. */
    dxgi_usage = 1024 * MIB;
    dxcore_nonlocal_available = true;
    dxgi_nonlocal_available = true;
    dxcore_local_queries = 0;
    dxgi_local_queries = 0;
    dxgi_nonlocal_queries = 0;
    during_dxcore_local = NULL;
}

static void record_release_already_reflected_in_wddm(void) {
    aimdo_add_vram_usage(-128 * MIB);
}

static void test_release_during_sample(void) {
    const char *status;
    bool fresh;

    reset();
    during_dxcore_local = record_release_already_reflected_in_wddm;
    assert(aimdo_xpu_wddm_live_deficit(true, NULL, &status, &fresh) == 64 * MIB);
    assert(strcmp(status, "usage_changed") == 0);
    assert(!fresh);
    assert(dxcore_local_queries == 1);

    /* The next call refreshes. Later cached reads also report the deficit. */
    assert(aimdo_xpu_wddm_live_deficit(false, NULL, &status, &fresh) == 64 * MIB);
    assert(strcmp(status, "fresh") == 0);
    assert(fresh);
    assert(aimdo_xpu_wddm_live_deficit(false, NULL, &status, NULL) == 64 * MIB);
    assert(strcmp(status, "cached") == 0);
    assert(dxcore_local_queries == 2);
}

static void publish_newer_sample(void) {
    dxcore_usage = 1792 * MIB;
    assert(aimdo_xpu_wddm_live_deficit(true, NULL, NULL, NULL) == 256 * MIB);
}

static void test_superseded_sample_uses_published_budget(void) {
    const char *status;
    bool fresh;

    reset();
    dxcore_usage = 1568 * MIB; /* Older query sees only 32 MiB of pressure. */
    during_dxcore_local = publish_newer_sample;
    ssize_t deficit = aimdo_xpu_wddm_live_deficit(true, NULL, &status, &fresh);
    assert(strcmp(status, "superseded") == 0);
    assert(fresh);
    assert(deferred_vbar_reclaim_target(deficit, 32 * MIB, 0, fresh) == 256 * MIB);
    assert(aimdo_xpu_wddm_live_deficit(false, NULL, NULL, NULL) == 256 * MIB);
    assert(dxcore_local_queries == 2);
}

static void test_incomplete_dxcore_tries_dxgi(void) {
    const char *method;
    bool fresh;

    reset();
    dxcore_nonlocal_available = false;
    ssize_t deficit = aimdo_xpu_wddm_live_deficit(true, &method, NULL, &fresh);
    assert(dxgi_local_queries == 1 && dxgi_nonlocal_queries == 1);
    assert(strcmp(method, "WDDM budget") == 0);
    assert(fresh);
    assert(deferred_vbar_reclaim_target(deficit, 288 * MIB, 0, fresh) == 0);

    dxgi_nonlocal_available = false;
    deficit = aimdo_xpu_wddm_live_deficit(true, &method, NULL, &fresh);
    assert(strcmp(method, "DXCore budget") == 0);
    assert(!fresh);
    assert(deficit == 64 * MIB);
    assert(deferred_vbar_reclaim_target(deficit, 288 * MIB, 0, fresh) == 288 * MIB);
}

static bool replace_released_bytes;
static bool change_every_read;

static HRESULT STDMETHODCALLTYPE query_during_accounting(
    IDXCoreAdapter *adapter, DXCoreAdapterState state, size_t input_size,
    const void *input, size_t output_size, void *output) {
    const DXCoreAdapterMemoryBudgetNodeSegmentGroup *segment = input;
    if (segment->segmentGroup != DXCoreSegmentGroup_Local) {
        return fake_dxcore_query(adapter, state, input_size, input, output_size, output);
    }

    const int64_t delta = (replace_released_bytes ? -128 : 128) * MIB;
    aimdo_add_vram_usage(delta);
    dxcore_usage += (uint64_t)delta;
    HRESULT result = fake_dxcore_query(adapter, state, input_size, input, output_size, output);
    if (replace_released_bytes) {
        aimdo_add_vram_usage(-delta);
        dxcore_usage -= (uint64_t)delta;
    }
    if (!change_every_read) {
        dxcore_vtable.QueryState = fake_dxcore_query;
    }
    return result;
}

static void script_accounting_during_query(bool replace, bool repeat) {
    replace_released_bytes = replace;
    change_every_read = repeat;
    dxcore_vtable.QueryState = query_during_accounting;
}

static void test_owner_rechecks_changed_accounting(bool replace) {
    const char *status;
    bool fresh;

    reset();
    script_accounting_during_query(replace, false);
    dxcore_usage = (replace ? 1600 : 1472) * MIB;
    ssize_t live = aimdo_xpu_owner_live_deficit(true, NULL, &status, &fresh);
    assert(deferred_vbar_reclaim_target(live, 32 * MIB, 0, fresh) == 64 * MIB);
    assert(fresh && dxcore_local_queries == 2);
    assert(aimdo_xpu_wddm_live_deficit(false, NULL, &status, NULL) == 64 * MIB);
    assert(strcmp(status, "cached") == 0);
}

static void test_only_advisory_owner_retries_once(void) {
    const char *status;
    bool fresh;

    reset();
    aimdo_xpu_owner_live_deficit(true, NULL, &status, &fresh);
    assert(fresh && dxcore_local_queries == 1);

    reset();
    script_accounting_during_query(true, true);
    ssize_t live = aimdo_xpu_owner_live_deficit(true, NULL, &status, &fresh);
    assert(!fresh && dxcore_local_queries == 2);
    assert(strcmp(status, "usage_changed") == 0);
    assert(device._wddm_published_generation == 0);
    assert(deferred_vbar_reclaim_target(live, 32 * MIB, 96 * MIB, fresh) == 96 * MIB);

    reset();
    script_accounting_during_query(true, true);
    aimdo_xpu_owner_live_deficit(false, NULL, &status, &fresh);
    assert(!fresh && dxcore_local_queries == 1);

    reset();
    script_accounting_during_query(true, true);
    aimdo_xpu_wddm_live_deficit(true, NULL, &status, &fresh);
    assert(!fresh && dxcore_local_queries == 1);
}

static void test_release_in_flight_blocks_publication(void) {
    bool fresh;

    reset();
    InterlockedIncrement64(&device._releases_started);
    aimdo_xpu_owner_live_deficit(true, NULL, NULL, &fresh);
    assert(!fresh && dxcore_local_queries == 2);
    assert(device._wddm_published_generation == 0);
    InterlockedIncrement64(&device._releases_finished);

    assert(aimdo_xpu_owner_live_deficit(true, NULL, NULL, &fresh) == 64 * MIB);
    assert(fresh && dxcore_local_queries == 3);
}

static void test_release_counters_preserve_saturating_debit(void) {
    reset();
    aimdo_subtract_vram_usage(2 * 1024 * MIB, true);
    aimdo_subtract_vram_usage(MIB, true);
    aimdo_subtract_vram_usage(0, true);
    assert(total_vram_usage == 0);
    assert(device._releases_finished == 2 && device._releases_started == 2);
}

int main(void) {
    test_release_during_sample();
    test_superseded_sample_uses_published_budget();
    test_incomplete_dxcore_tries_dxgi();
    test_owner_rechecks_changed_accounting(true);
    test_owner_rechecks_changed_accounting(false);
    test_only_advisory_owner_retries_once();
    test_release_in_flight_blocks_publication();
    test_release_counters_preserve_saturating_debit();
    puts("PASSED Windows WDDM budget sampling tests");
    return 0;
}
