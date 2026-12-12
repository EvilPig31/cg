#pragma once

namespace graphics::internal {
    struct FrameData;
}

namespace application {
    bool initialize();
    void shutdown();
    void update(double time);
    void render(const graphics::internal::FrameData& fd);
}