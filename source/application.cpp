#include "application.hpp"
#include "graphics.hpp"
#include "graphics_internal.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>
#include <stdexcept>
#include <array>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace application {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 color;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription bindingDescription{};
        bindingDescription.binding = 0;
        bindingDescription.stride = sizeof(Vertex);
        bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return bindingDescription;
    }

    static std::array<VkVertexInputAttributeDescription, 2> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 2> attributeDescriptions{};

        attributeDescriptions[0].binding = 0;
        attributeDescriptions[0].location = 0;
        attributeDescriptions[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        attributeDescriptions[0].offset = offsetof(Vertex, pos);

        attributeDescriptions[1].binding = 0;
        attributeDescriptions[1].location = 1;
        attributeDescriptions[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        attributeDescriptions[1].offset = offsetof(Vertex, color);

        return attributeDescriptions;
    }
};

// Вспомогательные функции для генерации додекаэдра
struct V3 { float x, y, z; };

float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
V3 normalize(V3 a) { float l = std::sqrt(dot(a, a)); return { a.x / l, a.y / l, a.z / l }; }

Vertex makeVertex(float x, float y, float z) {
    Vertex v;
    v.pos = glm::vec3(x, y, z);
    // Процедурный цвет: координаты из [-1, 1] в [0, 1]
    v.color = glm::vec3((x + 1.0f) * 0.5f, (y + 1.0f) * 0.5f, (z + 1.0f) * 0.5f);
    return v;
}

// Генерация додекаэдра
std::vector<Vertex> generateDodecahedronVertices() {
    std::vector<Vertex> vertices;
    const float phi = (1.0f + std::sqrt(5.0f)) / 2.0f;
    const float ip = 1.0f / phi;

    // 20 вершин
    std::vector<V3> pts;
    for (float x : {-1.0f, 1.0f})
        for (float y : {-1.0f, 1.0f})
            for (float z : {-1.0f, 1.0f})
                pts.push_back({x, y, z});
    for (float a : {-1.0f, 1.0f})
        for (float b : {-1.0f, 1.0f}) {
            pts.push_back({0.0f, a * ip, b * phi});
            pts.push_back({a * ip, b * phi, 0.0f});
            pts.push_back({a * phi, 0.0f, b * ip});
        }

    // Нормализуем на сферу радиуса sqrt(3)
    const float R = std::sqrt(3.0f);
    for (auto& p : pts) {
        p = { p.x / R, p.y / R, p.z / R };
        vertices.push_back(makeVertex(p.x, p.y, p.z));
    }

    return vertices;
}

std::vector<uint32_t> generateDodecahedronIndices(const std::vector<Vertex>& vertices) {
    std::vector<uint32_t> indices;
    const float phi = (1.0f + std::sqrt(5.0f)) / 2.0f;

    // Извлекаем позиции вершин
    std::vector<V3> pts;
    for (const auto& v : vertices) {
        pts.push_back({v.pos.x, v.pos.y, v.pos.z});
    }

    // Нормали 12 граней додекаэдра
    std::vector<V3> normals;
    for (float a : {-1.0f, 1.0f})
        for (float b : {-1.0f, 1.0f}) {
            normals.push_back({0.0f, a * phi, b});
            normals.push_back({a, 0.0f, b * phi});
            normals.push_back({a * phi, b, 0.0f});
        }

    // Для каждой грани находим 5 ближайших вершин и сортируем их
    for (V3 n : normals) {
        n = normalize(n);

        float best = -2.0f;
        for (auto& p : pts) best = std::max(best, dot(p, n));

        std::vector<uint16_t> face;
        for (size_t i = 0; i < pts.size(); ++i)
            if (dot(pts[i], n) > best - 1e-3f) face.push_back(static_cast<uint16_t>(i));

        V3 axis = (std::fabs(n.x) < 0.9f) ? V3{1, 0, 0} : V3{0, 1, 0};
        V3 u = normalize(cross(n, axis));
        V3 w = cross(n, u);

        std::vector<std::pair<float, uint16_t>> sorted;
        for (uint16_t idx : face)
            sorted.push_back({ std::atan2(dot(pts[idx], w), dot(pts[idx], u)), idx });
        std::sort(sorted.begin(), sorted.end());

        // Триангуляция веером
        for (size_t i = 1; i + 1 < sorted.size(); ++i) {
            indices.push_back(sorted[0].second);
            indices.push_back(sorted[i].second);
            indices.push_back(sorted[i + 1].second);
        }
    }

    return indices;
}

struct UniformBufferObject {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

VkBuffer vertexBuffer;
VmaAllocation vertexBufferAllocation;
VkBuffer indexBuffer;
VmaAllocation indexBufferAllocation;
VkBuffer uniformBuffer;
VmaAllocation uniformBufferAllocation;

VkDescriptorSetLayout descriptorSetLayout;
VkDescriptorPool descriptorPool;
VkDescriptorSet descriptorSet;

VkPipelineLayout pipelineLayout;
VkPipeline graphicsPipeline;

VkCommandPool stagingCommandPool;
VkCommandBuffer stagingCommandBuffer;
float rotation = 0.0f;

void createStagingResources() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = graphics::internal::context.graphics_queue_index;
    vkCreateCommandPool(graphics::internal::context.device, &poolInfo, nullptr, &stagingCommandPool);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = stagingCommandPool;
    allocInfo.commandBufferCount = 1;
    vkAllocateCommandBuffers(graphics::internal::context.device, &allocInfo, &stagingCommandBuffer);
}

void destroyStagingResources() {
    vkFreeCommandBuffers(graphics::internal::context.device, stagingCommandPool, 1, &stagingCommandBuffer);
    vkDestroyCommandPool(graphics::internal::context.device, stagingCommandPool, nullptr);
}

bool initialize() {
    createStagingResources();

    // Генерируем додекаэдр
    auto vertices = generateDodecahedronVertices();
    auto indices = generateDodecahedronIndices(vertices);

    // 1. Vertex Buffer
    VkDeviceSize vertexBufferSize = sizeof(vertices[0]) * vertices.size();
    VkBuffer stagingVertexBuffer; VmaAllocation stagingVertexBufferAllocation;
    graphics::createBuffer(graphics::internal::context.physical_device, graphics::internal::context.device, graphics::internal::context.allocator,
        vertexBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, stagingVertexBuffer, stagingVertexBufferAllocation);

    void* data;
    vmaMapMemory(graphics::internal::context.allocator, stagingVertexBufferAllocation, &data);
    memcpy(data, vertices.data(), (size_t)vertexBufferSize);
    vmaUnmapMemory(graphics::internal::context.allocator, stagingVertexBufferAllocation);

    graphics::createBuffer(graphics::internal::context.physical_device, graphics::internal::context.device, graphics::internal::context.allocator,
        vertexBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_ONLY, vertexBuffer, vertexBufferAllocation);

    graphics::copyBuffer(graphics::internal::context.device, stagingVertexBuffer, vertexBuffer, vertexBufferSize, graphics::internal::context.graphics_queue, stagingCommandPool);
    vmaDestroyBuffer(graphics::internal::context.allocator, stagingVertexBuffer, stagingVertexBufferAllocation);

    // 2. Index Buffer
    VkDeviceSize indexBufferSize = sizeof(indices[0]) * indices.size();
    VkBuffer stagingIndexBuffer; VmaAllocation stagingIndexBufferAllocation;
    graphics::createBuffer(graphics::internal::context.physical_device, graphics::internal::context.device, graphics::internal::context.allocator,
        indexBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY, stagingIndexBuffer, stagingIndexBufferAllocation);

    vmaMapMemory(graphics::internal::context.allocator, stagingIndexBufferAllocation, &data);
    memcpy(data, indices.data(), (size_t)indexBufferSize);
    vmaUnmapMemory(graphics::internal::context.allocator, stagingIndexBufferAllocation);

    graphics::createBuffer(graphics::internal::context.physical_device, graphics::internal::context.device, graphics::internal::context.allocator,
        indexBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_ONLY, indexBuffer, indexBufferAllocation);

    graphics::copyBuffer(graphics::internal::context.device, stagingIndexBuffer, indexBuffer, indexBufferSize, graphics::internal::context.graphics_queue, stagingCommandPool);
    vmaDestroyBuffer(graphics::internal::context.allocator, stagingIndexBuffer, stagingIndexBufferAllocation);

    // 3. Uniform Buffer
    VkDeviceSize uniformBufferSize = sizeof(UniformBufferObject);
    graphics::createBuffer(graphics::internal::context.physical_device, graphics::internal::context.device, graphics::internal::context.allocator,
        uniformBufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU, uniformBuffer, uniformBufferAllocation);

    // 4. Descriptor Set Layout
    VkDescriptorSetLayoutBinding uboLayoutBinding{};
    uboLayoutBinding.binding = 0;
    uboLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    uboLayoutBinding.descriptorCount = 1;
    uboLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &uboLayoutBinding;
    vkCreateDescriptorSetLayout(graphics::internal::context.device, &layoutInfo, nullptr, &descriptorSetLayout);

    // 5. Descriptor Pool & Set
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSize.descriptorCount = 1;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = 1;
    vkCreateDescriptorPool(graphics::internal::context.device, &poolInfo, nullptr, &descriptorPool);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &descriptorSetLayout;
    vkAllocateDescriptorSets(graphics::internal::context.device, &allocInfo, &descriptorSet);

    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = uniformBuffer;
    bufferInfo.offset = 0;
    bufferInfo.range = sizeof(UniformBufferObject);

    VkWriteDescriptorSet descriptorWrite{};
    descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrite.dstSet = descriptorSet;
    descriptorWrite.dstBinding = 0;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.pBufferInfo = &bufferInfo;
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &descriptorWrite, 0, nullptr);

    // 6. Pipeline Layout
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    vkCreatePipelineLayout(graphics::internal::context.device, &pipelineLayoutInfo, nullptr, &pipelineLayout);

    // 7. Graphics Pipeline
    auto vertShaderCode = graphics::readFile("shaders/shader.vert.spv");
    auto fragShaderCode = graphics::readFile("shaders/shader.frag.spv");

    VkShaderModule vertShaderModule = graphics::createShaderModule(graphics::internal::context.device, vertShaderCode);
    VkShaderModule fragShaderModule = graphics::createShaderModule(graphics::internal::context.device, fragShaderCode);

    VkPipelineShaderStageCreateInfo vertShaderStageInfo{};
    vertShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertShaderStageInfo.module = vertShaderModule;
    vertShaderStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo fragShaderStageInfo{};
    fragShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragShaderStageInfo.module = fragShaderModule;
    fragShaderStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo shaderStages[] = { vertShaderStageInfo, fragShaderStageInfo };

    auto bindingDescription = Vertex::getBindingDescription();
    auto attributeDescriptions = Vertex::getAttributeDescriptions();

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributeDescriptions.size());
    vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    std::vector<VkDynamicState> dynamicStates = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamicState.pDynamicStates = dynamicStates.data();

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;  // Отключаем culling для надежности
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInputInfo;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = graphics::internal::context.render_pass;
    pipelineInfo.subpass = 0;

    vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphicsPipeline);

    vkDestroyShaderModule(graphics::internal::context.device, fragShaderModule, nullptr);
    vkDestroyShaderModule(graphics::internal::context.device, vertShaderModule, nullptr);

    destroyStagingResources();
    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
    vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, descriptorSetLayout, nullptr);

    vmaDestroyBuffer(ctx.allocator, uniformBuffer, uniformBufferAllocation);
    vmaDestroyBuffer(ctx.allocator, indexBuffer, indexBufferAllocation);
    vmaDestroyBuffer(ctx.allocator, vertexBuffer, vertexBufferAllocation);
}

void update(double time) {
    rotation = static_cast<float>(time) * 0.5f;

    UniformBufferObject ubo{};
    ubo.model = glm::rotate(glm::mat4(1.0f), rotation, glm::vec3(0.0f, 1.0f, 0.0f));
    ubo.model = glm::rotate(ubo.model, rotation * 0.5f, glm::vec3(1.0f, 0.0f, 0.0f));

    ubo.view = glm::lookAt(glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));

    float aspectRatio = static_cast<float>(graphics::internal::context.swapchain_extent.width) / static_cast<float>(graphics::internal::context.swapchain_extent.height);
    ubo.proj = glm::perspective(glm::radians(45.0f), aspectRatio, 0.1f, 10.0f);
    ubo.proj[1][1] *= -1.0f;

    void* data;
    vmaMapMemory(graphics::internal::context.allocator, uniformBufferAllocation, &data);
    memcpy(data, &ubo, sizeof(ubo));
    vmaUnmapMemory(graphics::internal::context.allocator, uniformBufferAllocation);
}

void render(const graphics::internal::FrameData& fd) {
    VkClearValue clearValues[2];
    clearValues[0].color = { {0.1f, 0.1f, 0.15f, 1.0f} };
    clearValues[1].depthStencil = { 1.0f, 0 };

    VkRenderPassBeginInfo renderPassBegin{};
    renderPassBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassBegin.renderPass = graphics::internal::context.render_pass;
    renderPassBegin.framebuffer = fd.framebuffer;
    renderPassBegin.renderArea.offset = { 0, 0 };
    renderPassBegin.renderArea.extent = graphics::internal::context.swapchain_extent;
    renderPassBegin.clearValueCount = 2;
    renderPassBegin.pClearValues = clearValues;

    vkCmdBeginRenderPass(fd.command_buffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(graphics::internal::context.swapchain_extent.width);
    viewport.height = static_cast<float>(graphics::internal::context.swapchain_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = { 0, 0 };
    scissor.extent = graphics::internal::context.swapchain_extent;
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    VkBuffer vertexBuffers[] = { vertexBuffer };
    VkDeviceSize offsets[] = { 0 };
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

    vkCmdDrawIndexed(fd.command_buffer, 108, 1, 0, 0, 0);  // 12 граней * 3 треугольника * 3 индекса = 108

    vkCmdEndRenderPass(fd.command_buffer);
}

} // namespace application