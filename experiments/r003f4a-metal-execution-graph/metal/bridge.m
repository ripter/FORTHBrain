// R003.E minimal Gforth <-> Metal platform interoperability bridge.
//
// This file contains no numerical kernels and makes no neural/scheduling
// decisions.  It retains/releases Metal objects, exposes shared buffer storage,
// optionally wraps a page-aligned read-only mapping via newBufferWithBytesNoCopy:,
// compiles MSL source, encodes single or grouped dispatches selected by Forth,
// and enforces safe completion/drain on release so the GPU can never write into
// freed or reassigned storage.  The Forth layer owns all handles, buffer
// offsets, grouping boundaries, overlap placement, and grid geometry.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreFoundation/CoreFoundation.h>
#import <stdint.h>
#import <stdatomic.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <time.h>
#import <unistd.h>

// Deterministic test-only fault injection. Normal inference leaves this unset.
static int fbm_fault(const char *phase) {
    const char *requested = getenv("FORTHBRAIN_METAL_FAIL");
    return requested && strcmp(requested, phase) == 0;
}

static void fbm_set_error(char *dst, uint64_t capacity, NSString *message) {
    if (!dst || capacity == 0) return;
    const char *text = message ? message.UTF8String : "unknown Metal error";
    if (!text) text = "Metal error (message encoding failed)";
    snprintf(dst, (size_t)capacity, "%s", text);
}

static void fbm_clear_error(char *dst, uint64_t capacity) {
    if (dst && capacity) dst[0] = '\0';
}

static uint64_t fbm_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

// Explicit ownership evidence independent of MTLDevice allocator pooling.
static _Atomic(uint64_t) fbm_live_buffers = 0;
static _Atomic(uint64_t) fbm_live_groups = 0;

// ---------------------------------------------------------------------------
// R003.F.4A Zero-overhead-when-disabled C-side command-buffer timeline profiler.
// Shares exact CLOCK_UPTIME_RAW / CACurrentMediaTime() monotonic epoch with
// MTLCommandBuffer.GPUStartTime / GPUEndTime (verified <0.2 us diff by probe).
// Note: MTLCommandBuffer.kernelStartTime/EndTime measure host/kernel-driver
// submission time, NOT GPU shader duration; both pairs are stored separately.
// ---------------------------------------------------------------------------
#define FBM_PROF_MAX_RECORDS 65536

typedef struct fbm_prof_rec_s {
    uint64_t cmd_idx;
    uint32_t label_id;
    uint32_t dispatches;
    uint32_t barriers;
    uint32_t reserved;
    uint64_t enc_start_ns;
    uint64_t enc_end_ns;
    uint64_t commit_start_ns;
    uint64_t commit_end_ns;
    uint64_t wait_start_ns;
    uint64_t wait_end_ns;
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
    uint64_t drv_kstart_ns;
    uint64_t drv_kend_ns;
    uint8_t  gpu_valid;
    uint8_t  drv_valid;
    uint8_t  is_group;
    uint8_t  pad[5];
} fbm_prof_rec_t;

static int fbm_prof_enabled = 0;
static fbm_prof_rec_t *fbm_prof_buf = NULL;
static uint64_t fbm_prof_len = 0;
static uint64_t fbm_prof_seq = 0;
static uint64_t fbm_prof_dropped = 0;
static uint32_t fbm_prof_next_label = 0;
static uint64_t fbm_prof_upload_bytes = 0;
static uint64_t fbm_prof_upload_ns = 0;
static uint64_t fbm_prof_download_bytes = 0;
static uint64_t fbm_prof_download_ns = 0;
static uint64_t fbm_prof_upload_count = 0;
static uint64_t fbm_prof_download_count = 0;

static uint64_t fbm_sec_to_ns(double s) {
    if (!(s > 0.0)) return 0;
    return (uint64_t)(s * 1.0e9 + 0.5);
}

static void fbm_prof_push(const fbm_prof_rec_t *rec) {
    if (!fbm_prof_enabled || !fbm_prof_buf) return;
    if (fbm_prof_len < FBM_PROF_MAX_RECORDS) {
        fbm_prof_buf[fbm_prof_len++] = *rec;
    } else {
        fbm_prof_dropped++;
    }
}

void fbm_prof_set_enabled(int enabled) {
    if (enabled) {
        if (!fbm_prof_buf) {
            fbm_prof_buf = (fbm_prof_rec_t *)calloc(FBM_PROF_MAX_RECORDS,
                                                    sizeof(fbm_prof_rec_t));
        }
        fbm_prof_enabled = (fbm_prof_buf != NULL) ? 1 : 0;
    } else {
        fbm_prof_enabled = 0;
    }
}

int fbm_prof_is_enabled(void) {
    return fbm_prof_enabled;
}

void fbm_prof_reset(void) {
    fbm_prof_len = 0;
    fbm_prof_seq = 0;
    fbm_prof_dropped = 0;
    fbm_prof_next_label = 0;
    fbm_prof_upload_bytes = 0;
    fbm_prof_upload_ns = 0;
    fbm_prof_download_bytes = 0;
    fbm_prof_download_ns = 0;
    fbm_prof_upload_count = 0;
    fbm_prof_download_count = 0;
}

void fbm_prof_free(void) {
    fbm_prof_enabled = 0;
    if (fbm_prof_buf) {
        free(fbm_prof_buf);
        fbm_prof_buf = NULL;
    }
    fbm_prof_reset();
}

void fbm_prof_set_next_label(uint32_t label_id) {
    fbm_prof_next_label = label_id;
}

void fbm_prof_record_transfer(int dir, uint64_t bytes, uint64_t ns) {
    if (!fbm_prof_enabled) return;
    if (dir == 0) {
        fbm_prof_upload_bytes += bytes;
        fbm_prof_upload_ns += ns;
        fbm_prof_upload_count++;
    } else {
        fbm_prof_download_bytes += bytes;
        fbm_prof_download_ns += ns;
        fbm_prof_download_count++;
    }
}

uint64_t fbm_prof_count(void) {
    return fbm_prof_len;
}

// Summary array (20 doubles, all times in microseconds):
//  0: total_cmds
//  1: total_dispatches
//  2: total_barriers
//  3: dropped_records
//  4: encode_us
//  5: commit_us
//  6: host_wait_us
//  7: gpu_active_us            sum(GPUEnd - GPUStart)
//  8: driver_kernel_us         sum(kernelEnd - kernelStart) [CPU driver, NOT GPU]
//  9: queue_delay_us           sum(max(0, GPUStart - commit_end))
// 10: post_gpu_wait_us         sum(max(0, wait_end - GPUEnd))
// 11: gpu_overlap_with_cpu_us  sum(max(0, min(GPUEnd, wait_start) - max(GPUStart, commit_end)))
// 12: useful_gpu_during_wait_us sum(max(0, min(GPUEnd, wait_end) - max(GPUStart, wait_start)))
// 13: true_sync_overhead_us    encode + commit + sum(max(0, wait_dur - useful_gpu_during_wait))
// 14: gpu_idle_gap_us          sum(max(0, cmd[i].GPUStart - cmd[i-1].GPUEnd))
// 15: upload_us
// 16: upload_bytes
// 17: download_us
// 18: download_bytes
// 19: gpu_valid_cmds
int fbm_prof_get_summary(double *out, uint64_t count) {
    if (!out || count < 20) return -1;
    for (uint64_t i = 0; i < count; i++) out[i] = 0.0;
    uint64_t total_disp = 0, total_bar = 0, gpu_valid_n = 0;
    uint64_t enc_ns = 0, com_ns = 0, wait_ns = 0;
    uint64_t gpu_ns = 0, drv_ns = 0;
    uint64_t qdelay_ns = 0, post_wait_ns = 0;
    uint64_t overlap_cpu_ns = 0, useful_wait_ns = 0, sync_wait_only_ns = 0;
    uint64_t idle_gap_ns = 0;
    uint64_t prev_gpu_end = 0;
    int have_prev = 0;
    for (uint64_t i = 0; i < fbm_prof_len; i++) {
        const fbm_prof_rec_t *r = &fbm_prof_buf[i];
        total_disp += r->dispatches;
        total_bar += r->barriers;
        if (r->enc_end_ns >= r->enc_start_ns) enc_ns += (r->enc_end_ns - r->enc_start_ns);
        if (r->commit_end_ns >= r->commit_start_ns) com_ns += (r->commit_end_ns - r->commit_start_ns);
        uint64_t wdur = (r->wait_end_ns >= r->wait_start_ns) ? (r->wait_end_ns - r->wait_start_ns) : 0;
        wait_ns += wdur;
        if (r->drv_valid && r->drv_kend_ns >= r->drv_kstart_ns) {
            drv_ns += (r->drv_kend_ns - r->drv_kstart_ns);
        }
        uint64_t useful = 0;
        if (r->gpu_valid && r->gpu_end_ns >= r->gpu_start_ns) {
            gpu_valid_n++;
            gpu_ns += (r->gpu_end_ns - r->gpu_start_ns);
            if (r->gpu_start_ns > r->commit_end_ns) {
                qdelay_ns += (r->gpu_start_ns - r->commit_end_ns);
            }
            if (r->wait_end_ns > r->gpu_end_ns) {
                post_wait_ns += (r->wait_end_ns - r->gpu_end_ns);
            }
            uint64_t o0 = (r->gpu_start_ns > r->commit_end_ns) ? r->gpu_start_ns : r->commit_end_ns;
            uint64_t o1 = (r->gpu_end_ns < r->wait_start_ns) ? r->gpu_end_ns : r->wait_start_ns;
            if (o1 > o0) overlap_cpu_ns += (o1 - o0);
            uint64_t u0 = (r->gpu_start_ns > r->wait_start_ns) ? r->gpu_start_ns : r->wait_start_ns;
            uint64_t u1 = (r->gpu_end_ns < r->wait_end_ns) ? r->gpu_end_ns : r->wait_end_ns;
            if (u1 > u0) useful = (u1 - u0);
            useful_wait_ns += useful;
            if (have_prev && r->gpu_start_ns > prev_gpu_end) {
                idle_gap_ns += (r->gpu_start_ns - prev_gpu_end);
            }
            if (!have_prev || r->gpu_end_ns > prev_gpu_end) {
                prev_gpu_end = r->gpu_end_ns;
                have_prev = 1;
            }
        }
        if (wdur > useful) sync_wait_only_ns += (wdur - useful);
    }
    out[0] = (double)fbm_prof_len;
    out[1] = (double)total_disp;
    out[2] = (double)total_bar;
    out[3] = (double)fbm_prof_dropped;
    out[4] = (double)enc_ns / 1000.0;
    out[5] = (double)com_ns / 1000.0;
    out[6] = (double)wait_ns / 1000.0;
    out[7] = (double)gpu_ns / 1000.0;
    out[8] = (double)drv_ns / 1000.0;
    out[9] = (double)qdelay_ns / 1000.0;
    out[10] = (double)post_wait_ns / 1000.0;
    out[11] = (double)overlap_cpu_ns / 1000.0;
    out[12] = (double)useful_wait_ns / 1000.0;
    out[13] = (double)(enc_ns + com_ns + sync_wait_only_ns) / 1000.0;
    out[14] = (double)idle_gap_ns / 1000.0;
    out[15] = (double)fbm_prof_upload_ns / 1000.0;
    out[16] = (double)fbm_prof_upload_bytes;
    out[17] = (double)fbm_prof_download_ns / 1000.0;
    out[18] = (double)fbm_prof_download_bytes;
    out[19] = (double)gpu_valid_n;
    return 0;
}

int fbm_prof_dump_csv(const char *path, char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (!path || !path[0]) {
        fbm_set_error(error, error_capacity, @"empty CSV trace path");
        return -1;
    }
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fbm_set_error(error, error_capacity, @"failed to open CSV trace path");
        return -2;
    }
    fprintf(fp, "cmd_idx,label_id,is_group,dispatches,barriers,"
                "enc_start_ns,enc_end_ns,commit_start_ns,commit_end_ns,"
                "wait_start_ns,wait_end_ns,gpu_start_ns,gpu_end_ns,"
                "drv_kstart_ns,drv_kend_ns,gpu_valid,drv_valid\n");
    for (uint64_t i = 0; i < fbm_prof_len; i++) {
        const fbm_prof_rec_t *r = &fbm_prof_buf[i];
        fprintf(fp, "%llu,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u\n",
                (unsigned long long)r->cmd_idx, r->label_id, (unsigned)r->is_group,
                r->dispatches, r->barriers,
                (unsigned long long)r->enc_start_ns,
                (unsigned long long)r->enc_end_ns,
                (unsigned long long)r->commit_start_ns,
                (unsigned long long)r->commit_end_ns,
                (unsigned long long)r->wait_start_ns,
                (unsigned long long)r->wait_end_ns,
                (unsigned long long)r->gpu_start_ns,
                (unsigned long long)r->gpu_end_ns,
                (unsigned long long)r->drv_kstart_ns,
                (unsigned long long)r->drv_kend_ns,
                (unsigned)r->gpu_valid, (unsigned)r->drv_valid);
    }
    fclose(fp);
    return 0;
}

void *fbm_device_create(char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        if (fbm_fault("device")) {
            fbm_set_error(error, error_capacity, @"injected Metal device failure");
            return NULL;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fbm_set_error(error, error_capacity,
                          @"MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        return (__bridge_retained void *)device;
    }
}

void *fbm_queue_create(void *device_handle, char *error,
                       uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        if (fbm_fault("queue")) {
            fbm_set_error(error, error_capacity, @"injected Metal queue failure");
            return NULL;
        }
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            fbm_set_error(error, error_capacity,
                          @"newCommandQueue returned nil");
            return NULL;
        }
        return (__bridge_retained void *)queue;
    }
}

void fbm_release(void *handle) {
    if (handle) {
        id object = (__bridge_transfer id)handle;
        (void)object;
    }
}

int fbm_device_name(void *device_handle, char *output,
                    uint64_t output_capacity) {
    if (!output || output_capacity == 0) return -1;
    output[0] = '\0';
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        if (!device) return -2;
        const char *name = device.name.UTF8String;
        if (!name) return -3;
        if ((uint64_t)strlen(name) + 1 > output_capacity) return -4;
        snprintf(output, (size_t)output_capacity, "%s", name);
        return 0;
    }
}

int fbm_device_info_json(void *device_handle, char *output,
                         uint64_t output_capacity) {
    if (!output || output_capacity == 0) return -1;
    output[0] = '\0';
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        if (!device) return -2;
        MTLSize threads = device.maxThreadsPerThreadgroup;
        NSInteger apple_family = 0;
        if ([device supportsFamily:MTLGPUFamilyApple9]) apple_family = 9;
        else if ([device supportsFamily:MTLGPUFamilyApple8]) apple_family = 8;
        else if ([device supportsFamily:MTLGPUFamilyApple7]) apple_family = 7;
        else if ([device supportsFamily:MTLGPUFamilyApple6]) apple_family = 6;
        else if ([device supportsFamily:MTLGPUFamilyApple5]) apple_family = 5;
        else if ([device supportsFamily:MTLGPUFamilyApple4]) apple_family = 4;
        else if ([device supportsFamily:MTLGPUFamilyApple3]) apple_family = 3;
        else if ([device supportsFamily:MTLGPUFamilyApple2]) apple_family = 2;
        else if ([device supportsFamily:MTLGPUFamilyApple1]) apple_family = 1;
        NSDictionary *info = @{
            @"name": device.name ?: @"",
            @"registry_id": @(device.registryID),
            @"unified_memory": @(device.hasUnifiedMemory),
            @"low_power": @(device.isLowPower),
            @"removable": @(device.isRemovable),
            @"location": @(device.location),
            @"recommended_max_working_set_bytes":
                @(device.recommendedMaxWorkingSetSize),
            @"current_allocated_bytes": @(device.currentAllocatedSize),
            @"max_buffer_length": @(device.maxBufferLength),
            @"max_threads_per_threadgroup": @{
                @"width": @(threads.width), @"height": @(threads.height),
                @"depth": @(threads.depth)
            },
            @"highest_apple_gpu_family": @(apple_family),
            @"msl_binary64_scalar_supported": @NO
        };
        NSError *json_error = nil;
        NSData *data = [NSJSONSerialization dataWithJSONObject:info
            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
            error:&json_error];
        if (!data) {
            fbm_set_error(output, output_capacity,
                          json_error.localizedDescription);
            return -3;
        }
        if ((uint64_t)data.length + 1 > output_capacity) return -4;
        memcpy(output, data.bytes, data.length);
        output[data.length] = '\0';
        return 0;
    }
}

void *fbm_buffer_create(void *device_handle, uint64_t length,
                        char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        if (fbm_fault("buffer")) {
            fbm_set_error(error, error_capacity, @"injected Metal buffer failure");
            return NULL;
        }
        if (!device || length == 0 || length > device.maxBufferLength) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:
                    @"invalid buffer length %llu (device maximum %llu)",
                    (unsigned long long)length,
                    (unsigned long long)(device ? device.maxBufferLength : 0)]);
            return NULL;
        }
        id<MTLBuffer> buffer = [device newBufferWithLength:(NSUInteger)length
            options:MTLResourceStorageModeShared |
                    MTLResourceCPUCacheModeDefaultCache |
                    MTLResourceHazardTrackingModeDefault];
        if (!buffer) {
            fbm_set_error(error, error_capacity,
                          @"newBufferWithLength returned nil");
            return NULL;
        }
        void *handle = (__bridge_retained void *)buffer;
        atomic_fetch_add_explicit(&fbm_live_buffers, 1, memory_order_relaxed);
        return handle;
    }
}

void *fbm_buffer_wrap_nocopy(void *device_handle, void *ptr, uint64_t byte_len,
                             char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        if (fbm_fault("buffer_nocopy")) {
            fbm_set_error(error, error_capacity,
                          @"injected Metal no-copy buffer failure");
            return NULL;
        }
        if (!device || !ptr || byte_len == 0) {
            fbm_set_error(error, error_capacity,
                          @"invalid no-copy buffer arguments");
            return NULL;
        }
        uint64_t page_size = (uint64_t)getpagesize();
        if (page_size == 0 || ((uintptr_t)ptr % (uintptr_t)page_size) != 0) {
            fbm_set_error(error, error_capacity,
                          @"no-copy buffer pointer is not page-aligned");
            return NULL;
        }
        if (byte_len > UINT64_MAX - (page_size - 1)) {
            fbm_set_error(error, error_capacity,
                          @"no-copy buffer length overflow");
            return NULL;
        }
        uint64_t aligned_len = (byte_len + page_size - 1) & ~(page_size - 1);
        if (aligned_len > device.maxBufferLength) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:
                    @"no-copy buffer aligned length %llu exceeds device maximum %llu",
                    (unsigned long long)aligned_len,
                    (unsigned long long)device.maxBufferLength]);
            return NULL;
        }
        id<MTLBuffer> buffer = [device
            newBufferWithBytesNoCopy:ptr
                              length:(NSUInteger)aligned_len
                             options:MTLResourceStorageModeShared |
                                     MTLResourceCPUCacheModeDefaultCache |
                                     MTLResourceHazardTrackingModeDefault
                         deallocator:nil];
        if (!buffer) {
            fbm_set_error(error, error_capacity,
                          @"newBufferWithBytesNoCopy returned nil");
            return NULL;
        }
        void *handle = (__bridge_retained void *)buffer;
        atomic_fetch_add_explicit(&fbm_live_buffers, 1, memory_order_relaxed);
        return handle;
    }
}

void fbm_buffer_release(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        id object = (__bridge_transfer id)handle;
        (void)object;
        atomic_fetch_sub_explicit(&fbm_live_buffers, 1, memory_order_relaxed);
    }
}

uint64_t fbm_live_buffer_count(void) {
    return atomic_load_explicit(&fbm_live_buffers, memory_order_relaxed);
}

void *fbm_buffer_contents(void *buffer_handle) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_handle;
    return buffer ? buffer.contents : NULL;
}

uint64_t fbm_buffer_length(void *buffer_handle) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_handle;
    return buffer ? (uint64_t)buffer.length : 0;
}

uint64_t fbm_buffer_allocated_size(void *buffer_handle) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffer_handle;
    return buffer ? (uint64_t)buffer.allocatedSize : 0;
}

uint64_t fbm_device_current_allocated_size(void *device_handle) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
    return device ? (uint64_t)device.currentAllocatedSize : 0;
}

void *fbm_library_create(void *device_handle, const char *source,
                         uint64_t compile_flags, char *error,
                         uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        if (fbm_fault("library")) {
            fbm_set_error(error, error_capacity, @"injected Metal library failure");
            return NULL;
        }
        if (!device || !source) {
            fbm_set_error(error, error_capacity, @"null device or MSL source");
            return NULL;
        }
        NSString *text = [NSString stringWithUTF8String:source];
        if (!text) {
            fbm_set_error(error, error_capacity, @"MSL source is not UTF-8");
            return NULL;
        }
        NSError *compile_error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = (compile_flags & 1) != 0;
        id<MTLLibrary> library = [device newLibraryWithSource:text
            options:options error:&compile_error];
        if (!library) {
            fbm_set_error(error, error_capacity,
                compile_error.localizedDescription ?: @"MSL compilation failed");
            return NULL;
        }
        return (__bridge_retained void *)library;
    }
}

void *fbm_pipeline_create(void *device_handle, void *library_handle,
                          const char *entry, char *error,
                          uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
        id<MTLLibrary> library = (__bridge id<MTLLibrary>)library_handle;
        if (fbm_fault("pipeline")) {
            fbm_set_error(error, error_capacity, @"injected Metal pipeline failure");
            return NULL;
        }
        NSString *name = entry ? [NSString stringWithUTF8String:entry] : nil;
        if (!device || !library || !name) {
            fbm_set_error(error, error_capacity, @"invalid pipeline arguments");
            return NULL;
        }
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:@"MSL function not found: %@", name]);
            return NULL;
        }
        NSError *pipeline_error = nil;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function
                                                  error:&pipeline_error];
        if (!pipeline) {
            fbm_set_error(error, error_capacity,
                pipeline_error.localizedDescription ?: @"pipeline creation failed");
            return NULL;
        }
        return (__bridge_retained void *)pipeline;
    }
}

uint64_t fbm_pipeline_max_threads(void *pipeline_handle) {
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)pipeline_handle;
    return pipeline ? (uint64_t)pipeline.maxTotalThreadsPerThreadgroup : 0;
}

uint64_t fbm_pipeline_execution_width(void *pipeline_handle) {
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)pipeline_handle;
    return pipeline ? (uint64_t)pipeline.threadExecutionWidth : 0;
}

// Synchronous single-dispatch path with per-buffer byte offsets (used for
// zero-copy mmap weight slices in sync mode).
int fbm_dispatch_offsets(void *queue_handle, void *pipeline_handle,
                         void *const *buffers, const uint64_t *offsets,
                         uint64_t buffer_count,
                         const void *parameters, uint64_t parameter_length,
                         uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                         uint64_t threads_x, uint64_t threads_y, uint64_t threads_z,
                         double *timings, char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (timings) for (int n = 0; n < 5; n++) timings[n] = 0.0;
    if (fbm_fault("dispatch")) {
        fbm_set_error(error, error_capacity, @"injected Metal dispatch failure");
        return -7;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_handle;
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)pipeline_handle;
        if (!queue || !pipeline) {
            fbm_set_error(error, error_capacity, @"null queue or pipeline handle");
            return -1;
        }
        uint64_t t0 = fbm_now_ns();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) {
            fbm_set_error(error, error_capacity, @"commandBuffer returned nil");
            return -1;
        }
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (!encoder) {
            fbm_set_error(error, error_capacity,
                          @"computeCommandEncoder returned nil");
            return -2;
        }
        [encoder setComputePipelineState:pipeline];
        for (uint64_t index = 0; index < buffer_count; index++) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffers[index];
            if (!buffer) {
                [encoder endEncoding];
                fbm_set_error(error, error_capacity, @"null buffer handle");
                return -3;
            }
            uint64_t off = offsets ? offsets[index] : 0;
            if (off >= buffer.length) {
                [encoder endEncoding];
                fbm_set_error(error, error_capacity,
                              @"buffer offset out of range");
                return -7;
            }
            [encoder setBuffer:buffer offset:(NSUInteger)off
                       atIndex:(NSUInteger)index];
        }
        if (parameters && parameter_length) {
            [encoder setBytes:parameters length:(NSUInteger)parameter_length
                      atIndex:(NSUInteger)buffer_count];
        }
        if (!grid_x || !grid_y || !grid_z ||
            !threads_x || !threads_y || !threads_z ||
            threads_x * threads_y * threads_z >
                pipeline.maxTotalThreadsPerThreadgroup) {
            [encoder endEncoding];
            fbm_set_error(error, error_capacity, @"invalid dispatch geometry");
            return -4;
        }
        MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y,
                                   (NSUInteger)grid_z);
        MTLSize group = MTLSizeMake((NSUInteger)threads_x,
                                    (NSUInteger)threads_y,
                                    (NSUInteger)threads_z);
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        uint64_t t1 = fbm_now_ns();
        [command commit];
        uint64_t t2 = fbm_now_ns();
        [command waitUntilCompleted];
        uint64_t t3 = fbm_now_ns();
        if (timings) {
            timings[0] = (double)(t1 - t0) / 1.0e6;
            timings[1] = (double)(t2 - t1) / 1.0e6;
            timings[2] = (double)(t3 - t2) / 1.0e6;
            timings[3] = (double)(t3 - t0) / 1.0e6;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            timings[4] = (gs > 0.0 && ge >= gs) ? (ge - gs) * 1.0e3 : 0.0;
        }
        if (fbm_prof_enabled) {
            fbm_prof_rec_t rec;
            memset(&rec, 0, sizeof(rec));
            rec.cmd_idx = fbm_prof_seq++;
            rec.label_id = fbm_prof_next_label;
            fbm_prof_next_label = 0;
            rec.dispatches = 1;
            rec.enc_start_ns = t0;
            rec.enc_end_ns = t1;
            rec.commit_start_ns = t1;
            rec.commit_end_ns = t2;
            rec.wait_start_ns = t2;
            rec.wait_end_ns = t3;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            if (gs > 0.0 && ge >= gs) {
                rec.gpu_start_ns = fbm_sec_to_ns(gs);
                rec.gpu_end_ns = fbm_sec_to_ns(ge);
                rec.gpu_valid = 1;
            }
            double ks = command.kernelStartTime, ke = command.kernelEndTime;
            if (ks > 0.0 && ke >= ks) {
                rec.drv_kstart_ns = fbm_sec_to_ns(ks);
                rec.drv_kend_ns = fbm_sec_to_ns(ke);
                rec.drv_valid = 1;
            }
            fbm_prof_push(&rec);
        }
        if (command.status == MTLCommandBufferStatusError) {
            fbm_set_error(error, error_capacity,
                command.error.localizedDescription ?: @"GPU command failed");
            return -5;
        }
        if (command.status != MTLCommandBufferStatusCompleted) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:@"unexpected command status %ld",
                                           (long)command.status]);
            return -6;
        }
        return 0;
    }
}

// Synchronous single-dispatch path (retained for reference and diagnostics).
int fbm_dispatch(void *queue_handle, void *pipeline_handle,
                 void *const *buffers, uint64_t buffer_count,
                 const void *parameters, uint64_t parameter_length,
                 uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                 uint64_t threads_x, uint64_t threads_y, uint64_t threads_z,
                 double *timings, char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (timings) for (int n = 0; n < 5; n++) timings[n] = 0.0;
    if (fbm_fault("dispatch")) {
        fbm_set_error(error, error_capacity, @"injected Metal dispatch failure");
        return -7;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_handle;
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)pipeline_handle;
        if (!queue || !pipeline) {
            fbm_set_error(error, error_capacity, @"null queue or pipeline handle");
            return -1;
        }
        uint64_t t0 = fbm_now_ns();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) {
            fbm_set_error(error, error_capacity, @"commandBuffer returned nil");
            return -1;
        }
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (!encoder) {
            fbm_set_error(error, error_capacity,
                          @"computeCommandEncoder returned nil");
            return -2;
        }
        [encoder setComputePipelineState:pipeline];
        for (uint64_t index = 0; index < buffer_count; index++) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffers[index];
            if (!buffer) {
                [encoder endEncoding];
                fbm_set_error(error, error_capacity, @"null buffer handle");
                return -3;
            }
            [encoder setBuffer:buffer offset:0 atIndex:(NSUInteger)index];
        }
        if (parameters && parameter_length) {
            [encoder setBytes:parameters length:(NSUInteger)parameter_length
                      atIndex:(NSUInteger)buffer_count];
        }
        if (!grid_x || !grid_y || !grid_z ||
            !threads_x || !threads_y || !threads_z ||
            threads_x * threads_y * threads_z >
                pipeline.maxTotalThreadsPerThreadgroup) {
            [encoder endEncoding];
            fbm_set_error(error, error_capacity, @"invalid dispatch geometry");
            return -4;
        }
        MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y,
                                   (NSUInteger)grid_z);
        MTLSize group = MTLSizeMake((NSUInteger)threads_x,
                                    (NSUInteger)threads_y,
                                    (NSUInteger)threads_z);
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        uint64_t t1 = fbm_now_ns();
        [command commit];
        uint64_t t2 = fbm_now_ns();
        [command waitUntilCompleted];
        uint64_t t3 = fbm_now_ns();
        if (timings) {
            timings[0] = (double)(t1 - t0) / 1.0e6;
            timings[1] = (double)(t2 - t1) / 1.0e6;
            timings[2] = (double)(t3 - t2) / 1.0e6;
            timings[3] = (double)(t3 - t0) / 1.0e6;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            timings[4] = (gs > 0.0 && ge >= gs) ? (ge - gs) * 1.0e3 : 0.0;
        }
        if (fbm_prof_enabled) {
            fbm_prof_rec_t rec;
            memset(&rec, 0, sizeof(rec));
            rec.cmd_idx = fbm_prof_seq++;
            rec.label_id = fbm_prof_next_label;
            fbm_prof_next_label = 0;
            rec.dispatches = 1;
            rec.enc_start_ns = t0;
            rec.enc_end_ns = t1;
            rec.commit_start_ns = t1;
            rec.commit_end_ns = t2;
            rec.wait_start_ns = t2;
            rec.wait_end_ns = t3;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            if (gs > 0.0 && ge >= gs) {
                rec.gpu_start_ns = fbm_sec_to_ns(gs);
                rec.gpu_end_ns = fbm_sec_to_ns(ge);
                rec.gpu_valid = 1;
            }
            double ks = command.kernelStartTime, ke = command.kernelEndTime;
            if (ks > 0.0 && ke >= ks) {
                rec.drv_kstart_ns = fbm_sec_to_ns(ks);
                rec.drv_kend_ns = fbm_sec_to_ns(ke);
                rec.drv_valid = 1;
            }
            fbm_prof_push(&rec);
        }
        if (command.status == MTLCommandBufferStatusError) {
            fbm_set_error(error, error_capacity,
                command.error.localizedDescription ?: @"GPU command failed");
            return -5;
        }
        if (command.status != MTLCommandBufferStatusCompleted) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:@"unexpected command status %ld",
                                           (long)command.status]);
            return -6;
        }
        return 0;
    }
}

// ---------------------------------------------------------------------------
// R003.D.1 Forth-controlled grouped command buffer interface
// ---------------------------------------------------------------------------
enum fbm_group_state {
    FBM_GROUP_OPEN = 1,
    FBM_GROUP_COMMITTED = 2,
    FBM_GROUP_COMPLETED = 3,
    FBM_GROUP_ABANDONED = 4,
    FBM_GROUP_FAILED = 5
};

typedef struct fbm_group_s {
    void *command_retained; // (__bridge_retained id<MTLCommandBuffer>)
    void *encoder_retained; // (__bridge_retained id<MTLComputeCommandEncoder>) or NULL
    int state;
    uint32_t label_id;
    uint32_t barrier_count;
    uint64_t dispatch_count;
    uint64_t encode_ns_accum;
    uint64_t enc_start_ns;
    uint64_t enc_end_ns;
    uint64_t commit_start_ns;
    uint64_t commit_end_ns;
    uint64_t commit_ns;
} fbm_group_t;

uint64_t fbm_live_group_count(void) {
    return atomic_load_explicit(&fbm_live_groups, memory_order_relaxed);
}

void *fbm_group_begin(void *queue_handle, char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    @autoreleasepool {
        if (fbm_fault("group_command")) {
            fbm_set_error(error, error_capacity,
                          @"injected Metal group commandBuffer failure");
            return NULL;
        }
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_handle;
        if (!queue) {
            fbm_set_error(error, error_capacity, @"null command queue handle");
            return NULL;
        }
        uint64_t t0 = fbm_now_ns();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) {
            fbm_set_error(error, error_capacity,
                          @"commandBuffer returned nil for group");
            return NULL;
        }
        if (fbm_fault("group_encoder")) {
            fbm_set_error(error, error_capacity,
                          @"injected Metal group computeCommandEncoder failure");
            return NULL;
        }
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            fbm_set_error(error, error_capacity,
                          @"computeCommandEncoder returned nil for group");
            return NULL;
        }
        uint64_t t1 = fbm_now_ns();
        fbm_group_t *grp = (fbm_group_t *)calloc(1, sizeof(fbm_group_t));
        if (!grp) {
            [encoder endEncoding];
            fbm_set_error(error, error_capacity, @"out of memory allocating group");
            return NULL;
        }
        grp->command_retained = (__bridge_retained void *)command;
        grp->encoder_retained = (__bridge_retained void *)encoder;
        grp->state = FBM_GROUP_OPEN;
        grp->label_id = fbm_prof_next_label;
        fbm_prof_next_label = 0;
        grp->barrier_count = 0;
        grp->dispatch_count = 0;
        grp->encode_ns_accum = (t1 >= t0) ? (t1 - t0) : 0;
        grp->enc_start_ns = t0;
        grp->enc_end_ns = t1;
        grp->commit_start_ns = 0;
        grp->commit_end_ns = 0;
        grp->commit_ns = 0;
        atomic_fetch_add_explicit(&fbm_live_groups, 1, memory_order_relaxed);
        return grp;
    }
}

void fbm_group_set_label(void *group_handle, uint32_t label_id) {
    if (!group_handle) return;
    ((fbm_group_t *)group_handle)->label_id = label_id;
}

int fbm_group_memory_barrier(void *group_handle, char *error,
                             uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (!group_handle) {
        fbm_set_error(error, error_capacity, @"null group handle");
        return -1;
    }
    fbm_group_t *grp = (fbm_group_t *)group_handle;
    if (grp->state != FBM_GROUP_OPEN || !grp->encoder_retained) {
        fbm_set_error(error, error_capacity, @"group is not open for barrier");
        return -2;
    }
    if (fbm_fault("group_barrier")) {
        grp->state = FBM_GROUP_FAILED;
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc =
                (__bridge_transfer id<MTLComputeCommandEncoder>)grp->encoder_retained;
            grp->encoder_retained = NULL;
            [enc endEncoding];
        }
        fbm_set_error(error, error_capacity,
                      @"injected Metal group barrier failure");
        return -8;
    }
    @autoreleasepool {
        uint64_t t0 = fbm_now_ns();
        id<MTLComputeCommandEncoder> encoder =
            (__bridge id<MTLComputeCommandEncoder>)grp->encoder_retained;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        uint64_t t1 = fbm_now_ns();
        grp->encode_ns_accum += (t1 >= t0) ? (t1 - t0) : 0;
        grp->barrier_count++;
        return 0;
    }
}

int fbm_group_encode(void *group_handle, void *pipeline_handle,
                     void *const *buffers, const uint64_t *offsets,
                     uint64_t buffer_count,
                     const void *parameters, uint64_t parameter_length,
                     uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                     uint64_t threads_x, uint64_t threads_y, uint64_t threads_z,
                     char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (!group_handle) {
        fbm_set_error(error, error_capacity, @"null group handle");
        return -1;
    }
    fbm_group_t *grp = (fbm_group_t *)group_handle;
    if (grp->state != FBM_GROUP_OPEN || !grp->encoder_retained) {
        fbm_set_error(error, error_capacity, @"group is not open for encoding");
        return -2;
    }
    if (fbm_fault("group_encode")) {
        grp->state = FBM_GROUP_FAILED;
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc =
                (__bridge_transfer id<MTLComputeCommandEncoder>)grp->encoder_retained;
            grp->encoder_retained = NULL;
            [enc endEncoding];
        }
        fbm_set_error(error, error_capacity,
                      @"injected Metal group encode failure");
        return -8;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)pipeline_handle;
        id<MTLComputeCommandEncoder> encoder =
            (__bridge id<MTLComputeCommandEncoder>)grp->encoder_retained;
        if (!pipeline) {
            fbm_set_error(error, error_capacity, @"null pipeline handle");
            return -3;
        }
        if (buffer_count > 0 && !buffers) {
            fbm_set_error(error, error_capacity, @"null buffer array");
            return -4;
        }
        if (!grid_x || !grid_y || !grid_z ||
            !threads_x || !threads_y || !threads_z ||
            threads_x * threads_y * threads_z >
                pipeline.maxTotalThreadsPerThreadgroup) {
            fbm_set_error(error, error_capacity, @"invalid group dispatch geometry");
            return -5;
        }
        uint64_t t0 = fbm_now_ns();
        [encoder setComputePipelineState:pipeline];
        for (uint64_t index = 0; index < buffer_count; index++) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffers[index];
            if (!buffer) {
                fbm_set_error(error, error_capacity, @"null buffer handle in group");
                return -6;
            }
            uint64_t off = offsets ? offsets[index] : 0;
            if (off >= buffer.length) {
                fbm_set_error(error, error_capacity,
                              @"buffer offset out of range in group");
                return -7;
            }
            [encoder setBuffer:buffer offset:(NSUInteger)off
                       atIndex:(NSUInteger)index];
        }
        if (parameters && parameter_length) {
            [encoder setBytes:parameters length:(NSUInteger)parameter_length
                      atIndex:(NSUInteger)buffer_count];
        }
        MTLSize grid = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y,
                                   (NSUInteger)grid_z);
        MTLSize group = MTLSizeMake((NSUInteger)threads_x,
                                    (NSUInteger)threads_y,
                                    (NSUInteger)threads_z);
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        uint64_t t1 = fbm_now_ns();
        grp->encode_ns_accum += (t1 >= t0) ? (t1 - t0) : 0;
        grp->dispatch_count++;
        return 0;
    }
}

int fbm_group_commit(void *group_handle, char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (!group_handle) {
        fbm_set_error(error, error_capacity, @"null group handle");
        return -1;
    }
    fbm_group_t *grp = (fbm_group_t *)group_handle;
    if (grp->state != FBM_GROUP_OPEN || !grp->encoder_retained) {
        fbm_set_error(error, error_capacity, @"group is not open to commit");
        return -2;
    }
    if (grp->dispatch_count == 0) {
        fbm_set_error(error, error_capacity, @"cannot commit empty group");
        return -3;
    }
    @autoreleasepool {
        uint64_t t0 = fbm_now_ns();
        id<MTLComputeCommandEncoder> encoder =
            (__bridge_transfer id<MTLComputeCommandEncoder>)grp->encoder_retained;
        grp->encoder_retained = NULL;
        [encoder endEncoding];
        if (fbm_fault("group_commit")) {
            grp->state = FBM_GROUP_ABANDONED;
            fbm_set_error(error, error_capacity,
                          @"injected Metal group commit failure");
            return -8;
        }
        uint64_t t1 = fbm_now_ns();
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)grp->command_retained;
        [command commit];
        uint64_t t2 = fbm_now_ns();
        grp->encode_ns_accum += (t1 >= t0) ? (t1 - t0) : 0;
        grp->enc_end_ns = t1;
        grp->commit_start_ns = t1;
        grp->commit_end_ns = t2;
        grp->commit_ns = (t2 >= t1) ? (t2 - t1) : 0;
        grp->state = FBM_GROUP_COMMITTED;
        return 0;
    }
}

// timings receives five binary64 milliseconds values:
// [encode, commit, wait, blocking CPU total (encode+commit+wait), GPU execution].
// GPU execution overlaps wait (and any CPU work scheduled between commit and wait).
int fbm_group_wait(void *group_handle, double *timings,
                   char *error, uint64_t error_capacity) {
    fbm_clear_error(error, error_capacity);
    if (timings) for (int n = 0; n < 5; n++) timings[n] = 0.0;
    if (!group_handle) {
        fbm_set_error(error, error_capacity, @"null group handle");
        return -1;
    }
    fbm_group_t *grp = (fbm_group_t *)group_handle;
    if (grp->state != FBM_GROUP_COMMITTED || !grp->command_retained) {
        fbm_set_error(error, error_capacity, @"group is not committed");
        return -2;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)grp->command_retained;
        uint64_t t0 = fbm_now_ns();
        // Always drain GPU completion before returning, even on injected faults.
        [command waitUntilCompleted];
        uint64_t t1 = fbm_now_ns();
        uint64_t wait_ns = (t1 >= t0) ? (t1 - t0) : 0;
        if (timings) {
            timings[0] = (double)grp->encode_ns_accum / 1.0e6;
            timings[1] = (double)grp->commit_ns / 1.0e6;
            timings[2] = (double)wait_ns / 1.0e6;
            timings[3] = (double)(grp->encode_ns_accum + grp->commit_ns + wait_ns) / 1.0e6;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            timings[4] = (gs > 0.0 && ge >= gs) ? (ge - gs) * 1.0e3 : 0.0;
        }
        if (fbm_prof_enabled) {
            fbm_prof_rec_t rec;
            memset(&rec, 0, sizeof(rec));
            rec.cmd_idx = fbm_prof_seq++;
            rec.label_id = grp->label_id;
            rec.dispatches = (uint32_t)grp->dispatch_count;
            rec.barriers = grp->barrier_count;
            rec.is_group = 1;
            rec.enc_start_ns = grp->enc_start_ns;
            rec.enc_end_ns = grp->enc_end_ns;
            rec.commit_start_ns = grp->commit_start_ns;
            rec.commit_end_ns = grp->commit_end_ns;
            rec.wait_start_ns = t0;
            rec.wait_end_ns = t1;
            double gs = command.GPUStartTime, ge = command.GPUEndTime;
            if (gs > 0.0 && ge >= gs) {
                rec.gpu_start_ns = fbm_sec_to_ns(gs);
                rec.gpu_end_ns = fbm_sec_to_ns(ge);
                rec.gpu_valid = 1;
            }
            double ks = command.kernelStartTime, ke = command.kernelEndTime;
            if (ks > 0.0 && ke >= ks) {
                rec.drv_kstart_ns = fbm_sec_to_ns(ks);
                rec.drv_kend_ns = fbm_sec_to_ns(ke);
                rec.drv_valid = 1;
            }
            fbm_prof_push(&rec);
        }
        if (fbm_fault("group_wait")) {
            grp->state = FBM_GROUP_FAILED;
            fbm_set_error(error, error_capacity,
                          @"injected Metal group wait failure");
            return -8;
        }
        if (fbm_fault("group_gpu_error")) {
            grp->state = FBM_GROUP_FAILED;
            fbm_set_error(error, error_capacity,
                          @"injected Metal GPU execution error");
            return -9;
        }
        if (command.status == MTLCommandBufferStatusError) {
            grp->state = FBM_GROUP_FAILED;
            fbm_set_error(error, error_capacity,
                command.error.localizedDescription ?: @"grouped GPU command failed");
            return -5;
        }
        if (command.status != MTLCommandBufferStatusCompleted) {
            grp->state = FBM_GROUP_FAILED;
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:@"unexpected group command status %ld",
                                           (long)command.status]);
            return -6;
        }
        grp->state = FBM_GROUP_COMPLETED;
        return 0;
    }
}

void fbm_group_release(void *group_handle) {
    if (!group_handle) return;
    fbm_group_t *grp = (fbm_group_t *)group_handle;
    @autoreleasepool {
        if (grp->encoder_retained) {
            id<MTLComputeCommandEncoder> encoder =
                (__bridge_transfer id<MTLComputeCommandEncoder>)grp->encoder_retained;
            grp->encoder_retained = NULL;
            [encoder endEncoding];
        }
        if (grp->command_retained) {
            id<MTLCommandBuffer> command =
                (__bridge_transfer id<MTLCommandBuffer>)grp->command_retained;
            grp->command_retained = NULL;
            // Safety guarantee: never release storage while a committed command
            // buffer could still be writing to it on the GPU.
            if (grp->state == FBM_GROUP_COMMITTED) {
                [command waitUntilCompleted];
            }
            (void)command;
        }
        grp->state = FBM_GROUP_ABANDONED;
    }
    free(grp);
    atomic_fetch_sub_explicit(&fbm_live_groups, 1, memory_order_relaxed);
}
