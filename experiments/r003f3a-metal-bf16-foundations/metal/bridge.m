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
            timings[4] = (double)(command.GPUEndTime - command.GPUStartTime) * 1.0e3;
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
            timings[4] = (double)(command.GPUEndTime - command.GPUStartTime) * 1.0e3;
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
    uint64_t dispatch_count;
    uint64_t encode_ns_accum;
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
        grp->dispatch_count = 0;
        grp->encode_ns_accum = (t1 >= t0) ? (t1 - t0) : 0;
        grp->commit_ns = 0;
        atomic_fetch_add_explicit(&fbm_live_groups, 1, memory_order_relaxed);
        return grp;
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
            double gpu_s = command.GPUEndTime - command.GPUStartTime;
            timings[4] = (gpu_s > 0.0) ? (gpu_s * 1.0e3) : 0.0;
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
