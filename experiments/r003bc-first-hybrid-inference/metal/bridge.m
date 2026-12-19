// R003.B/C minimal Gforth <-> Metal platform interoperability bridge.
//
// This file contains no numerical kernels and makes no neural/scheduling
// decisions.  It only retains/releases Metal objects, exposes shared buffer
// storage, compiles MSL source, and encodes the dispatch selected by Forth.
// The Forth layer owns all handles and chooses every buffer and grid size.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreFoundation/CoreFoundation.h>
#import <stdint.h>
#import <stdatomic.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <time.h>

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
    // Balances __bridge_retained without naming a concrete Objective-C class.
    if (handle) {
        id object = (__bridge_transfer id)handle;
        (void)object; // ARC releases object at the end of this scope.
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
        // Query actual device support; do not infer capabilities from the name.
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
            // Metal Shading Language has no double scalar type.  This is an
            // MSL language property, not a claim about host ARM64 binary64.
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
        if (length == 0 || length > device.maxBufferLength) {
            fbm_set_error(error, error_capacity,
                [NSString stringWithFormat:
                    @"invalid buffer length %llu (device maximum %llu)",
                    (unsigned long long)length,
                    (unsigned long long)device.maxBufferLength]);
            return NULL;
        }
        // Shared storage gives CPU and GPU the same allocation on Apple
        // unified memory.  It does NOT remove the need for completion
        // synchronization; Forth must wait before reading results.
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
        if (!source) {
            fbm_set_error(error, error_capacity, @"null MSL source");
            return NULL;
        }
        NSString *text = [NSString stringWithUTF8String:source];
        if (!text) {
            fbm_set_error(error, error_capacity, @"MSL source is not UTF-8");
            return NULL;
        }
        NSError *compile_error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // Forth selects this explicitly.  R003.A uses flags=0 (safe/default
        // precision, no fast-math relaxation); bit 0 is an opt-in experiment.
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
        if (!name) {
            fbm_set_error(error, error_capacity, @"invalid shader entry name");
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

// timings receives five binary64 milliseconds values:
// [encode, commit, wait, CPU total, GPU execution].  GPU execution overlaps
// wait; these values are phases/observations, not five additive intervals.
// buffers is an array of retained MTLBuffer handles supplied by Forth.
// parameters, when non-empty, are bound immediately after those buffers.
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
