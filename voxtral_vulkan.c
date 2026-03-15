#include "voxtral_vulkan.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "voxtral_vulkan_shaders.h"

static VkInstance instance;
static VkPhysicalDevice physicalDevice;
static VkDevice device;
static VkQueue computeQueue;
static uint32_t computeQueueFamilyIndex;
static VkCommandPool commandPool;
static VkDescriptorPool descriptorPool;
static VkDescriptorSetLayout descriptorSetLayout;
static VkPipelineLayout pipelineLayout;
static VkPipeline computePipeline;

static int is_initialized = 0;

typedef struct {
    const uint16_t *src_ptr;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDescriptorSet descriptorSet;
} vox_vulkan_weight_cache_t;

static vox_vulkan_weight_cache_t *weight_cache = NULL;
static size_t weight_cache_count = 0;
static size_t weight_cache_capacity = 0;

static vox_vulkan_weight_cache_t* find_weight_cache(const uint16_t *src_ptr) {
    for (size_t i = 0; i < weight_cache_count; i++) {
        if (weight_cache[i].src_ptr == src_ptr) return &weight_cache[i];
    }
    return NULL;
}

int vox_vulkan_init(void) {
    if (is_initialized) return 1;

    VkApplicationInfo appInfo = {0};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Voxtral";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "No Engine";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo createInfo = {0};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    if (vkCreateInstance(&createInfo, NULL, &instance) != VK_SUCCESS) {
        return 0;
    }

    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, NULL);
    if (deviceCount == 0) return 0;

    VkPhysicalDevice *devices = malloc(deviceCount * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices);
    physicalDevice = devices[0];
    free(devices);

    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, NULL);
    VkQueueFamilyProperties *queueFamilies = malloc(queueFamilyCount * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies);

    computeQueueFamilyIndex = -1;
    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            computeQueueFamilyIndex = i;
            break;
        }
    }
    free(queueFamilies);
    if (computeQueueFamilyIndex == (uint32_t)-1) return 0;

    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueCreateInfo = {0};
    queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueCreateInfo.queueFamilyIndex = computeQueueFamilyIndex;
    queueCreateInfo.queueCount = 1;
    queueCreateInfo.pQueuePriorities = &queuePriority;

    VkDeviceCreateInfo deviceCreateInfo = {0};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;
    deviceCreateInfo.queueCreateInfoCount = 1;

    if (vkCreateDevice(physicalDevice, &deviceCreateInfo, NULL, &device) != VK_SUCCESS) {
        return 0;
    }

    vkGetDeviceQueue(device, computeQueueFamilyIndex, 0, &computeQueue);

    VkCommandPoolCreateInfo poolInfo = {0};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = computeQueueFamilyIndex;
    if (vkCreateCommandPool(device, &poolInfo, NULL, &commandPool) != VK_SUCCESS) {
        return 0;
    }

    VkDescriptorPoolSize poolSize = {0};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 3 * 1024; // Support up to 1024 cached weight sets

    VkDescriptorPoolCreateInfo descPoolInfo = {0};
    descPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descPoolInfo.poolSizeCount = 1;
    descPoolInfo.pPoolSizes = &poolSize;
    descPoolInfo.maxSets = 1024;
    descPoolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;

    if (vkCreateDescriptorPool(device, &descPoolInfo, NULL, &descriptorPool) != VK_SUCCESS) {
        return 0;
    }

    VkDescriptorSetLayoutBinding bindings[3] = {0};
    for(int i=0; i<3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo = {0};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, NULL, &descriptorSetLayout) != VK_SUCCESS) {
        return 0;
    }

    VkPushConstantRange pushConstantRange = {0};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(int) * 3;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo = {0};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, NULL, &pipelineLayout) != VK_SUCCESS) {
        return 0;
    }

    // Ensure the SPIR-V code is correctly aligned for uint32_t
    uint32_t* alignedSpvCode = malloc(voxtral_vulkan_sgemm_spv_len + 3);
    memcpy(alignedSpvCode, voxtral_vulkan_sgemm_spv, voxtral_vulkan_sgemm_spv_len);

    VkShaderModuleCreateInfo createModuleInfo = {0};
    createModuleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createModuleInfo.codeSize = voxtral_vulkan_sgemm_spv_len;
    createModuleInfo.pCode = alignedSpvCode;

    VkShaderModule computeShaderModule;
    if (vkCreateShaderModule(device, &createModuleInfo, NULL, &computeShaderModule) != VK_SUCCESS) {
        return 0;
    }

    VkComputePipelineCreateInfo pipelineInfo = {0};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = computeShaderModule;
    pipelineInfo.stage.pName = "main";
    pipelineInfo.layout = pipelineLayout;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, NULL, &computePipeline) != VK_SUCCESS) {
        free(alignedSpvCode);
        return 0;
    }

    vkDestroyShaderModule(device, computeShaderModule, NULL);
    free(alignedSpvCode);

    is_initialized = 1;
    return 1;
}

int vox_vulkan_available(void) {
    return is_initialized;
}

void vox_vulkan_shutdown(void) {
    if (!is_initialized) return;
    for (size_t i = 0; i < weight_cache_count; i++) {
        vkDestroyBuffer(device, weight_cache[i].buffer, NULL);
        vkFreeMemory(device, weight_cache[i].memory, NULL);
    }
    free(weight_cache);
    weight_cache = NULL;
    weight_cache_count = 0;
    weight_cache_capacity = 0;

    vkDestroyPipeline(device, computePipeline, NULL);
    vkDestroyPipelineLayout(device, pipelineLayout, NULL);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, NULL);
    vkDestroyDescriptorPool(device, descriptorPool, NULL);
    vkDestroyCommandPool(device, commandPool, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    is_initialized = 0;
}

static uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return 0;
}

static void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer* buffer, VkDeviceMemory* bufferMemory) {
    VkBufferCreateInfo bufferInfo = {0};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device, &bufferInfo, NULL, buffer) != VK_SUCCESS) {
        printf("failed to create buffer!\n");
        return;
    }

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(device, *buffer, &memRequirements);

    VkMemoryAllocateInfo allocInfo = {0};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

    if (vkAllocateMemory(device, &allocInfo, NULL, bufferMemory) != VK_SUCCESS) {
        printf("failed to allocate buffer memory!\n");
        return;
    }

    vkBindBufferMemory(device, *buffer, *bufferMemory, 0);
}

void vox_vulkan_sgemm_bf16(int M, int N, int K, const float *A, const uint16_t *B_bf16, float *C) {
    VkBuffer bufferA, bufferC;
    VkDeviceMemory memoryA, memoryC;

    VkDeviceSize sizeA = M * K * sizeof(float);
    VkDeviceSize sizeC = M * N * sizeof(float);

    vox_vulkan_weight_cache_t* cache_entry = find_weight_cache(B_bf16);
    if (!cache_entry) {
        vox_vulkan_warmup_bf16(B_bf16, N * K);
        cache_entry = find_weight_cache(B_bf16);
        if (!cache_entry) {
            printf("Failed to cache weights for SGEMM\n");
            return;
        }
    }

    VkDescriptorSet descriptorSet = cache_entry->descriptorSet;

    createBuffer(sizeA, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &bufferA, &memoryA);
    createBuffer(sizeC, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &bufferC, &memoryC);

    void* dataA;
    vkMapMemory(device, memoryA, 0, sizeA, 0, &dataA);
    memcpy(dataA, A, sizeA);
    vkUnmapMemory(device, memoryA);

    VkDescriptorBufferInfo bufferInfoA = {0};
    bufferInfoA.buffer = bufferA;
    bufferInfoA.offset = 0;
    bufferInfoA.range = sizeA;

    VkDescriptorBufferInfo bufferInfoC = {0};
    bufferInfoC.buffer = bufferC;
    bufferInfoC.offset = 0;
    bufferInfoC.range = sizeC;

    VkWriteDescriptorSet descriptorWrites[2] = {0};

    descriptorWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[0].dstSet = descriptorSet;
    descriptorWrites[0].dstBinding = 0;
    descriptorWrites[0].dstArrayElement = 0;
    descriptorWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrites[0].descriptorCount = 1;
    descriptorWrites[0].pBufferInfo = &bufferInfoA;

    descriptorWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[1].dstSet = descriptorSet;
    descriptorWrites[1].dstBinding = 2;
    descriptorWrites[1].dstArrayElement = 0;
    descriptorWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrites[1].descriptorCount = 1;
    descriptorWrites[1].pBufferInfo = &bufferInfoC;

    vkUpdateDescriptorSets(device, 2, descriptorWrites, 0, NULL);

    VkCommandBufferAllocateInfo allocInfoCmd = {0};
    allocInfoCmd.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfoCmd.commandPool = commandPool;
    allocInfoCmd.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfoCmd.commandBufferCount = 1;

    VkCommandBuffer commandBuffer;
    if (vkAllocateCommandBuffers(device, &allocInfoCmd, &commandBuffer) != VK_SUCCESS) {
        printf("failed to allocate command buffers!\n");
        return;
    }

    VkCommandBufferBeginInfo beginInfo = {0};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        printf("failed to begin recording command buffer!\n");
        return;
    }

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);

    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0, NULL);

    int params[3] = {M, N, K};
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(int) * 3, params);

    vkCmdDispatch(commandBuffer, (uint32_t)((N + 15) / 16), (uint32_t)((M + 15) / 16), 1);

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        printf("failed to record command buffer!\n");
        return;
    }

    VkSubmitInfo submitInfo = {0};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    if (vkQueueSubmit(computeQueue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
        printf("failed to submit compute command buffer!\n");
        return;
    }

    vkQueueWaitIdle(computeQueue);

    void* dataC;
    vkMapMemory(device, memoryC, 0, sizeC, 0, &dataC);
    memcpy(C, dataC, sizeC);
    vkUnmapMemory(device, memoryC);

    vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
    vkDestroyBuffer(device, bufferA, NULL);
    vkFreeMemory(device, memoryA, NULL);
    vkDestroyBuffer(device, bufferC, NULL);
    vkFreeMemory(device, memoryC, NULL);
}

void vox_vulkan_warmup_bf16(const uint16_t *bf16_weights, size_t num_elements) {
    if (!is_initialized) return;

    if (find_weight_cache(bf16_weights)) return; // Already cached

    if (weight_cache_count >= weight_cache_capacity) {
        weight_cache_capacity = weight_cache_capacity == 0 ? 32 : weight_cache_capacity * 2;
        weight_cache = realloc(weight_cache, weight_cache_capacity * sizeof(vox_vulkan_weight_cache_t));
    }

    vox_vulkan_weight_cache_t *entry = &weight_cache[weight_cache_count++];
    entry->src_ptr = bf16_weights;

    VkDeviceSize sizeB = num_elements * sizeof(float);
    createBuffer(sizeB, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &entry->buffer, &entry->memory);

    void* dataB;
    vkMapMemory(device, entry->memory, 0, sizeB, 0, &dataB);
    float* b_f32 = (float*)dataB;
    for (size_t i = 0; i < num_elements; ++i) {
        uint32_t f32_bits = ((uint32_t)bf16_weights[i]) << 16;
        memcpy(&b_f32[i], &f32_bits, sizeof(float));
    }
    vkUnmapMemory(device, entry->memory);

    VkDescriptorSetAllocateInfo allocInfo = {0};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &descriptorSetLayout;

    if (vkAllocateDescriptorSets(device, &allocInfo, &entry->descriptorSet) != VK_SUCCESS) {
        printf("failed to allocate descriptor sets for cached weights!\n");
        return;
    }

    VkDescriptorBufferInfo bufferInfoB = {0};
    bufferInfoB.buffer = entry->buffer;
    bufferInfoB.offset = 0;
    bufferInfoB.range = sizeB;

    VkWriteDescriptorSet descriptorWrite = {0};
    descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrite.dstSet = entry->descriptorSet;
    descriptorWrite.dstBinding = 1; // Binding 1 is for MatrixB
    descriptorWrite.dstArrayElement = 0;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.pBufferInfo = &bufferInfoB;

    vkUpdateDescriptorSets(device, 1, &descriptorWrite, 0, NULL);
}
