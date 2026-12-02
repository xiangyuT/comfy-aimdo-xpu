#pragma once

#include "gpu_dispatch.h"
#include "debug.h"

/* NOTE: cuda_runtime.h is banned here. Always use the driver APIs.
 * Keep SDK headers out of this project and add any required duck-types
 * to the repo-owned ABI headers instead.
 */

typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;

/* WDDM can require substantially more progress residency than the allocation
 * that first crosses the sampled budget.  Use one shared Windows/XPU floor for
 * both VBAR allocation retry and synchronous file-to-VBAR copy pressure. */
#if defined(AIMDO_XPU) && (defined(_WIN32) || defined(_WIN64))
#define AIMDO_XPU_WDDM_RECLAIM_FLOOR (512ULL << 20)
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(_WIN32) && !defined(_WIN64)
#include <sys/mman.h>
/* Work around ROCm VMM unmap behavior by reprotecting the range after unmap.
 * On systems where this is fixed, remapping PROT_NONE is harmless.
 */
#define unmap_workaround(va, size) \
    mmap((void *)(va), (size), PROT_NONE, \
         MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE | MAP_ANONYMOUS, -1, 0)
#else
#define unmap_workaround(va, size)
#endif

#include <string.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <assert.h>

/* control.c */
bool cuda_budget_deficit(const char **prevailing_deficit_method);

#if defined(_WIN32) || defined(_WIN64)

#define SHARED_EXPORT __declspec(dllexport)

#include <BaseTsd.h>
#if defined(AIMDO_XPU)
#include <windows.h>
#include "windows-vbar-reclaim.h"
#endif

typedef SSIZE_T ssize_t;

/* shmem-detect.c */
bool aimdo_wddm_init(CUdevice dev);
void aimdo_wddm_cleanup();
void aimdo_wddm_force_poll(void);
#if defined(AIMDO_XPU)
ssize_t aimdo_xpu_wddm_live_deficit(bool force, const char **method,
                                    const char **sample_status,
                                    bool *fresh_budget);
ssize_t aimdo_xpu_owner_live_deficit(bool advisory, const char **method,
                                     const char **sample_status,
                                     bool *fresh_budget);
SHARED_EXPORT
int64_t get_simple_vram_headroom(void);
#else
bool poll_budget_deficit(const char **prevailing_deficit_method);
#endif
/* cuda-detour.c */
bool aimdo_setup_hooks();
void aimdo_teardown_hooks();

#else

#define SHARED_EXPORT

static inline bool aimdo_wddm_init(CUdevice dev) { return true; }
static inline void aimdo_wddm_cleanup() {}
static inline void aimdo_wddm_force_poll(void) {}
bool aimdo_setup_hooks(void);
void aimdo_teardown_hooks(void);

static inline bool poll_budget_deficit(const char **prevailing_deficit_method) {
    return cuda_budget_deficit(prevailing_deficit_method);
}

#endif

/* module-load.c */
void *aimdo_find_loaded_module(const char *const *libraries, size_t library_count);

#include "control.h"

#if defined(AIMDO_XPU) && (defined(_WIN32) || defined(_WIN64))
static inline uint64_t aimdo_recorded_vram_usage(void) {
    return (uint64_t)InterlockedCompareExchange64(
        (volatile LONG64 *)&g_devctx->_total_vram_usage, 0, 0);
}
static inline void aimdo_subtract_vram_usage(uint64_t bytes, bool saturate) {
    volatile LONG64 *usage = (volatile LONG64 *)&g_devctx->_total_vram_usage;

    if (!bytes) {
        return;
    }
    InterlockedIncrement64(&g_devctx->_releases_started);
    if (saturate) {
        uint64_t current = aimdo_recorded_vram_usage();

        for (;;) {
            uint64_t remaining = bytes < current ? current - bytes : 0;
            uint64_t observed = (uint64_t)InterlockedCompareExchange64(
                usage, (LONG64)remaining, (LONG64)current);

            if (observed == current) {
                break;
            }
            current = observed;
        }
    } else {
        InterlockedAdd64(usage, (LONG64)(0 - bytes));
    }
    InterlockedIncrement64(&g_devctx->_releases_finished);
}
static inline void aimdo_add_vram_usage(int64_t delta) {
    if (delta < 0) {
        aimdo_subtract_vram_usage(0 - (uint64_t)delta, false);
    } else {
        InterlockedAdd64((volatile LONG64 *)&g_devctx->_total_vram_usage, delta);
    }
}
#define total_vram_usage (aimdo_recorded_vram_usage())
#else
#define total_vram_usage (g_devctx->_total_vram_usage)
#define aimdo_add_vram_usage(delta) ((void)(total_vram_usage += (uint64_t)(delta)))
#endif

#define cuInit                      g_cuda.p_cuInit
#define cuGetErrorString            g_cuda.p_cuGetErrorString
#define cuCtxGetDevice              g_cuda.p_cuCtxGetDevice
#define cuCtxSynchronize            g_cuda.p_cuCtxSynchronize
#define cuDeviceGet                 g_cuda.p_cuDeviceGet
#define cuDeviceGetAttribute        g_cuda.p_cuDeviceGetAttribute
#define cuDeviceTotalMem            g_cuda.p_cuDeviceTotalMem
#define cuDeviceGetName             g_cuda.p_cuDeviceGetName
#define cuMemGetInfo                g_cuda.p_cuMemGetInfo
#define cuMemAllocHost              g_cuda.p_cuMemAllocHost
#define cuMemFreeHost               g_cuda.p_cuMemFreeHost
#define cuMemHostRegister           g_cuda.p_cuMemHostRegister
#define cuMemHostUnregister         g_cuda.p_cuMemHostUnregister
#define cuMemAddressReserve         g_cuda.p_cuMemAddressReserve
#define cuMemAddressFree            g_cuda.p_cuMemAddressFree
#define cuMemCreate                 g_cuda.p_cuMemCreate
#define cuMemMap                    g_cuda.p_cuMemMap
#define cuMemSetAccess              g_cuda.p_cuMemSetAccess
#define cuMemUnmap                  g_cuda.p_cuMemUnmap
#define cuMemRelease                g_cuda.p_cuMemRelease
#define cuMemcpyHtoDAsync           g_cuda.p_cuMemcpyHtoDAsync
#define cuMemcpyDtoHAsync           g_cuda.p_cuMemcpyDtoHAsync
#define cuEventCreate               g_cuda.p_cuEventCreate
#define cuEventDestroy              g_cuda.p_cuEventDestroy
#define cuEventRecord               g_cuda.p_cuEventRecord
#define cuEventSynchronize          g_cuda.p_cuEventSynchronize
#define cuDeviceGetLuid             g_cuda.p_cuDeviceGetLuid

#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* NOTE: align_to must be power of 2 */
#define ALIGN_UP(x, align_to) (((x) + (align_to) - 1) & ~((align_to) - 1))

#define CUDA_PAGE_SIZE   (2 << 20)
#define CUDA_ALIGN_UP(s) ALIGN_UP(s, CUDA_PAGE_SIZE)

typedef unsigned long long ull;
#define K 1024
#define M (K * K)
#define G (M * K)

/* debug.c */
extern int log_level;
extern uint64_t log_shot_counter;
const char *get_level_str(int level);
void log_reset_shots();
void aimdo_log(int level, const char *file, int line, const char *format, ...);

#define do_log(do_shot_counter, level, ...) {                                                   \
    static _Thread_local uint64_t _sc_;                                                         \
    if ((!log_level || log_level >= (level)) && _sc_ < log_shot_counter) {                      \
        _sc_ = (do_shot_counter) ? log_shot_counter : 0;                                        \
        aimdo_log((level), __FILE__, __LINE__, __VA_ARGS__);                                    \
    }                                                                                           \
}

#define log(level, ...) do_log(false, level, __VA_ARGS__)
#define log_shot(level, ...) do_log(true, level, __VA_ARGS__)

/* The default VRAM headroom. Different deficit methods with BYO headroom */
#define VRAM_HEADROOM (256 * 1024 * 1024)
extern int64_t simple_vram_headroom;

static inline ssize_t budget_deficit(size_t size) {
#if defined(AIMDO_XPU) && (defined(_WIN32) || defined(_WIN64))
    const char *method;
    ssize_t deficit = (ssize_t)budget_with_growth(
        aimdo_xpu_wddm_live_deficit(false, &method, NULL, NULL), size);
    if (deficit > 0) {
        log(DEBUG, "%s: Prevailing Method: %s Deficit: %zu Extra Headroom: %zu Alloc Size %zu\n",
            __func__, method, (size_t)deficit / M, (size_t)extra_vram_headroom / M,
            size / M);
    }
    return deficit;
#else
    ssize_t deficit_simple, deficit_delta;
    ssize_t deficit;
    const char *prevailing_deficit_method = "unknown";

    poll_budget_deficit(&prevailing_deficit_method);
    deficit_simple = (ssize_t)(total_vram_usage + size) + (ssize_t)simple_vram_headroom -
                     (ssize_t)vram_capacity;
    deficit_delta = deficit_sync + (ssize_t)total_vram_usage -
                    (ssize_t)total_vram_last_check + (ssize_t)size;
    deficit = MAX(deficit_simple, deficit_delta) + (ssize_t)extra_vram_headroom;
    if (deficit > 0) {
        log(DEBUG, "%s: Prevailing Method: %s Deficit: %zu Extra Headroom: %zu Alloc Size %zu\n", __func__,
            deficit_simple > deficit_delta ? "simple" : prevailing_deficit_method,
            (size_t)deficit / M, (size_t)extra_vram_headroom / M, size / M);
    }
    return deficit;
#endif
}

static inline int check_cu_impl(CUresult res, const char *label, int oom_level, int error_level) {
    if (res != CUDA_SUCCESS) {
        const char* desc;
        if (cuGetErrorString(res, &desc) != CUDA_SUCCESS) {
            desc = "<FATAL - CANNOT PARSE CUDA ERROR CODE>";

        }
        log(res == CUDA_ERROR_OUT_OF_MEMORY ? oom_level : error_level,
            "CUDA API FAILED (%d): %s: %s\n", (int)res, label, desc);
    }
    return (res == CUDA_SUCCESS);
}
#define CHECK_CU(x) check_cu_impl((x), #x, VVERBOSE, DEBUG)
#define CHECK_CU_OOM_ERROR(x) check_cu_impl((x), #x, AIMDO_LOG_ERROR, DEBUG)
#define CHECK_CU_ERROR(x) check_cu_impl((x), #x, VVERBOSE, AIMDO_LOG_ERROR)

static inline CUresult three_stooges(CUdeviceptr vaddr, size_t size, int device,
                                     CUmemGenericAllocationHandle *handle) {
    CUmemGenericAllocationHandle h = 0;
    CUresult err;

    CUmemAllocationProp prop = {
        .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
    };

    CUmemAccessDesc accessDesc = {
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
        .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };

    if (!CHECK_CU_ERROR(err = cuMemCreate(&h, size, &prop, 0))) {
        goto fail;
    }
    if (!CHECK_CU_ERROR(err = cuMemMap(vaddr, size, 0, h, 0))) {
        goto fail_mmap;
    }
    if (!CHECK_CU_ERROR(err = cuMemSetAccess(vaddr, size, &accessDesc, 1))) {
        goto fail_access;
    }
    aimdo_add_vram_usage((int64_t)size);

    *handle = h;
    return CUDA_SUCCESS;

fail_access:
    CHECK_CU_ERROR(cuMemUnmap(vaddr, size));
    unmap_workaround(vaddr, size);
fail_mmap:
    CHECK_CU_ERROR(cuMemRelease(h));
fail:
    return err;
}

/* vrambuf.c */
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
bool va_pool_init(void);
void va_pool_cleanup(void);
#else
static inline bool va_pool_init(void) { return true; }
static inline void va_pool_cleanup(void) {}
#endif

/* model_vbar.c */
bool vbars_free(ssize_t size);
#ifdef AIMDO_XPU
bool vbars_free_for_allocator(ssize_t size);
#endif
SHARED_EXPORT
uint64_t vbars_analyze(void *devctx, bool only_dirty);

#if defined(AIMDO_XPU) && (defined(_WIN32) || defined(_WIN64))
/* dispatch.cpp: per-queue retirement tokens for non-blocking reclaim */
bool aimdo_xpu_register_consumer_queue(void *queue, int device);
uint64_t aimdo_xpu_retire_token_current(void *queue, int device);
size_t aimdo_xpu_retire_snapshot(uint64_t *completed, size_t count,
                                 bool force_submit);
/* model_vbar.c */
size_t vbars_free_retired(ssize_t size);
size_t vbars_free_all_retired(void);
void vbars_request_reclaim(ssize_t size);
void vbars_request_pressure_recheck(ssize_t size);
SHARED_EXPORT
bool vbar_unpin_stream(void *devctx, void *vbar, uint64_t offset, uint64_t size,
                       uint64_t stream);
SHARED_EXPORT
bool vbar_register_consumer_stream(void *devctx, void *vbar, uint64_t offset,
                                   uint64_t size, uint64_t stream);
SHARED_EXPORT
bool vbar_consumer_acquire(void *devctx, void *vbar, uint64_t offset,
                           uint64_t size, uint32_t kind);
SHARED_EXPORT
int vbar_consumer_release(void *devctx, void *vbar, uint64_t offset,
                          uint64_t size, uint32_t kind, uint64_t stream);
SHARED_EXPORT
void vbar_get_page_states(void *devctx, void *vbar, uint64_t *out,
                          size_t max_pages);
#endif

/* pyt-cu-alloc.c */
int aimdo_cuda_malloc(CUdeviceptr *dptr, size_t size,
                      CUresult (*true_cuMemAlloc_v2)(CUdeviceptr*, size_t));
int aimdo_cuda_free(CUdeviceptr dptr,
                    CUresult (*true_cuMemFree_v2)(CUdeviceptr));

int aimdo_cuda_malloc_async(CUdeviceptr *devPtr, size_t size, CUstream hStream,
                            CUresult (*true_cuMemAllocAsync)(CUdeviceptr*, size_t, CUstream));
int aimdo_cuda_free_async(CUdeviceptr devPtr, CUstream hStream,
                          CUresult (*true_cuMemFreeAsync)(CUdeviceptr, CUstream));

bool malloc_graph_alloc(CUdeviceptr *ptr, size_t size, CUstream stream, int *result);
bool malloc_graph_free(CUdeviceptr ptr, CUstream stream, int *result);
#ifdef AIMDO_XPU
SHARED_EXPORT
bool malloc_graph_free_owned(CUdeviceptr ptr, CUstream owner_stream, int *result);
SHARED_EXPORT
bool malloc_graph_test_fail_next_page_creates(unsigned attempts);
SHARED_EXPORT
bool malloc_graph_destroy_checked(void *handle);
SHARED_EXPORT
bool malloc_graph_destroy_terminal(void *handle);
SHARED_EXPORT
bool malloc_graph_test_fail_next_destroy_release(void *handle, unsigned stage);
SHARED_EXPORT
bool malloc_graph_test_arm_driver_release(void *handle, unsigned stage,
                                        unsigned error_kind);
SHARED_EXPORT
bool aimdo_xpu_test_arm_vmm_release(unsigned stage, unsigned error_kind);
SHARED_EXPORT
unsigned aimdo_xpu_test_pending_vmm_release(void);
#endif
bool malloc_graph_sync_paused(void);

bool allocations_init(void);
void allocations_cleanup(void);
void allocations_lock(void);
void allocations_unlock(void);
void allocations_analyze(bool only_dirty);
SHARED_EXPORT
void aimdo_analyze(void *devctx);
