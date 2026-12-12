#pragma once
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <vector>
#include <string>

namespace graphics {
    std::vector<char> readFile(const std::string& filename);
    VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code);
    void createBuffer(VkPhysicalDevice physicalDevice, VkDevice device, VmaAllocator allocator,
                      VkDeviceSize size, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage,
                      VkBuffer& buffer, VmaAllocation& allocation);
    void copyBuffer(VkDevice device, VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size,
                    VkQueue graphicsQueue, VkCommandPool commandPool);
}