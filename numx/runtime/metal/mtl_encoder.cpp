#include "mtl_encoder.h"

namespace nx::runtime::metal {
    void MTLEncoder::encode_mtl_buffer(const void *buff, isize size) {
        MTL::Buffer *mtl_buffer = m_ctx->get_device()->newBuffer(buff, size, MTL::ResourceStorageModeShared, nullptr);
        m_buffers.push_back(mtl_buffer);
        m_encoder->setBuffer(mtl_buffer, 0, m_buffer_index++);
    }

    void MTLEncoder::set_pipeline_state(const std::string &kernel_name) {
        MTLKernelPtr kernel = m_ctx->get_kernel(kernel_name);

        if (!kernel) {
            throw std::runtime_error(std::format("No kernel named {}.", kernel_name));
        }

        m_encoder->setComputePipelineState(kernel->get_state().get());
    }

    void MTLEncoder::dispatch_threads(isize grid_nthread, isize threadgroup_nthread) {
        MTL::Size grid_size = MTL::Size::Make(grid_nthread, 1, 1);
        MTL::Size threadgroup_size = MTL::Size::Make(threadgroup_nthread, 1, 1);
        dispatch_threads(grid_size, threadgroup_size);
    }

    void MTLEncoder::dispatch_threads(MTL::Size grid_size, MTL::Size threadgroup_size) {
        m_encoder->dispatchThreads(grid_size, threadgroup_size);
        m_encoder->endEncoding();
        m_cmd_buffer->commit();
    }

    double MTLEncoder::time_to_complete() {
        m_cmd_buffer->waitUntilCompleted();
        CFTimeInterval start = m_cmd_buffer->GPUStartTime();
        CFTimeInterval end = m_cmd_buffer->GPUEndTime();
        return end - start;
    }
} // namespace nx::runtime::metal