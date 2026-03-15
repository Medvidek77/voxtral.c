/*
 * voxtral_vulkan.h - Vulkan GPU acceleration for Voxtral inference
 *
 * Provides Vulkan compute accelerated matrix multiplication.
 */

#ifndef VOXTRAL_VULKAN_H
#define VOXTRAL_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize Vulkan acceleration. Returns 1 on success, 0 if unavailable. */
int vox_vulkan_init(void);

/* Check if Vulkan is initialized and available. */
int vox_vulkan_available(void);

/* Cleanup all Vulkan resources. */
void vox_vulkan_shutdown(void);

/*
 * GPU-accelerated matrix multiplication with bf16 weights.
 * C[M,N] = A[M,K] @ B^T[N,K]
 *
 * A is f32 (activations), B is bf16 (weights), C is f32 (output).
 * B is always transposed (row-major weight layout).
 */
void vox_vulkan_sgemm_bf16(int M, int N, int K,
                           const float *A,
                           const uint16_t *B_bf16,
                           float *C);

/*
 * Pre-warm the bf16->f32 cache for a weight tensor.
 */
void vox_vulkan_warmup_bf16(const uint16_t *bf16_weights, size_t num_elements);

#ifdef __cplusplus
}
#endif

#endif /* VOXTRAL_VULKAN_H */
