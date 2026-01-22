#include "cache.h"

namespace nx::runtime {
    std::pair<isize, isize> Cache::get_pool_and_block_size(isize size) {
        // Round up to the nearest power of 2
        isize block_size = std::bit_ceil(static_cast<size_t>(size));
        isize pool_capacity = block_size * s_blocks_per_pool;
        pool_capacity = align_to(pool_capacity, s_alignment);
        return {pool_capacity, block_size};
    }

    Cache::~Cache() {
        // Log profiler data before cleanup if enabled
        bool profiler_enabled = m_memory_profiler->is_enabled();
        BufferPool *pool;

        if (profiler_enabled) {
            std::println("Allocated {}B for buffer pools...", m_memory_profiler->get_pool_memory());
        }

        // Free all currently used pools
        for (Resource *resource : *m_used_pools) {
            pool = static_cast<BufferPool *>(resource);

            if (profiler_enabled) {
                m_memory_profiler->trace_free_pool(pool->get_capacity());
            }

            delete pool;
        }

        // Free all available free pools organized by size
        for (const auto &[bucket, free_pools] : m_free_pools_by_size) {
            for (Resource *resource : *free_pools) {
                pool = static_cast<BufferPool *>(resource);

                if (profiler_enabled) {
                    m_memory_profiler->trace_free_pool(pool->get_capacity());
                }

                delete pool;
            }
        }

        if (profiler_enabled) {
            std::println("Leaked {}B from buffer pools...", m_memory_profiler->get_pool_memory());
        }

        m_free_pools_by_size.clear();
    }

    BufferBlock *Cache::alloc_block(isize size) {
        if (size <= 0) {
            throw std::invalid_argument(std::format("Attemped to allocate a block of non-positive size {}B.", size));
        }

        auto [pool_capacity, block_size] = get_pool_and_block_size(size);
        BufferPool *pool;

        // Case 1: No pool exists for this block size yet - create a new one
        if (!m_free_pools_by_size.contains(block_size)) {
            auto [iter, inserted] = m_free_pools_by_size.emplace(block_size, std::make_shared<ResourceList>());
            pool = new BufferPool(pool_capacity, block_size, m_allocator);

            if (m_memory_profiler->is_enabled()) {
                m_memory_profiler->trace_alloc_pool(pool_capacity);
            }

            iter->second->push(pool);
            // Note: no need to check if the pool is empty since each pool is initialized with s_blocks_per_pool blocks
            return pool->alloc_block();
        }

        // Case 2: Pool exists but is empty - create a new pool
        ResourceListPtr free_pools = m_free_pools_by_size.at(block_size);

        if (free_pools->empty()) {
            pool = new BufferPool(pool_capacity, block_size, m_allocator);

            if (m_memory_profiler->is_enabled()) {
                m_memory_profiler->trace_alloc_pool(pool_capacity);
            }

            free_pools->push(pool);
            return pool->alloc_block();
        }

        // Case 3: Available pool exists with free blocks - allocate from it
        pool = static_cast<BufferPool *>(free_pools->peek());
        BufferBlock *block = pool->alloc_block();

        // If pool becomes full after this allocation, move it to used pools
        if (pool->empty()) {
            free_pools->pop();
            m_used_pools->push(pool);
        }

        return block;
    }

    void Cache::free_block(BufferBlock *block) {
        if (!block) {
            throw std::invalid_argument("Attempted to free a null block.");
        }

        BufferPool *pool = block->get_pool();

        if (!pool) {
            throw std::invalid_argument("Attempted to free a block with no pool.");
        }

        // Retrieve the free pools list for this block size and check if pool is currently full
        ResourceListPtr free_pools = m_free_pools_by_size.at(pool->get_block_size());
        bool is_empty = pool->empty();
        pool->free_block(block);

        // If pool was full before freeing, move it back to the free pools list
        if (is_empty) {
            m_used_pools->unlink(pool);
            free_pools->push(pool);
        }
    }
} // namespace nx::runtime
