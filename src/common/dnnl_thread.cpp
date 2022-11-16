#include <functional>

#include "dnnl_thread.hpp"
#include "common/ittnotify.hpp"

namespace dnnl {
namespace impl {

void parallel(int nthr, const std::function<void(int, int)> &f) {
    nthr = adjust_num_threads(nthr, INT64_MAX);
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_SEQ
    for (int i = 0; i < nthr; ++i) {
        f(i, nthr);
    }
#else
    auto task_primitive_kind = itt::primitive_task_get_current_kind();
    auto task_primitive_info = itt::primitive_task_get_current_info();
    auto task_primitive_log_kind = itt::primitive_task_get_current_log_kind();
    auto task_primitive_itt_id = itt::primitive_task_get_itt_id();
    bool itt_enable = itt::get_itt(itt::__itt_task_level_high);
#if DNNL_CPU_THREADING_RUNTIME != DNNL_RUNTIME_THREADPOOL
    // Tasks must be always submitted to a threadpool, it will handle them
    // properly.
    if (nthr == 1) {
        f(0, 1);
        return;
    }
#endif
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_OMP
#pragma omp parallel num_threads(nthr)
    {
        int nthr_ = omp_get_num_threads();
        int ithr_ = omp_get_thread_num();
        assert(nthr_ == nthr);
        if (ithr_ && itt_enable) {
            itt::primitive_task_start(
                    task_primitive_kind, task_primitive_log_kind);
            itt::primitive_add_metadata_and_id(task_primitive_info,
                    task_primitive_log_kind, task_primitive_itt_id);
        }
        f(ithr_, nthr_);
        if (ithr_ && itt_enable)
            itt::primitive_task_end(task_primitive_log_kind);
    }
#elif DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_TBB
    tbb::parallel_for(
            0, nthr,
            [&](int ithr) {
                bool mark_task = itt::primitive_task_get_current_kind()
                        == primitive_kind::undefined;
                if (mark_task && itt_enable) {
                    itt::primitive_task_start(
                            task_primitive_kind, task_primitive_log_kind);
                    itt::primitive_add_metadata_and_id(task_primitive_info,
                            task_primitive_log_kind, task_primitive_itt_id);
                }
                f(ithr, nthr);
                if (mark_task && itt_enable)
                    itt::primitive_task_end(task_primitive_log_kind);
            },
            tbb::static_partitioner());
#elif DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_TBB_AUTO
    tbb::parallel_for(
            0, nthr, [&](int ithr) { f(ithr, nthr); });
#elif DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
    using namespace dnnl::impl::threadpool_utils;
    dnnl::threadpool_interop::threadpool_iface *tp = get_active_threadpool();
    if (!tp || dnnl_in_parallel()) {
        threadpool_utils::deactivate_threadpool();
        for (int ithr = 0; ithr < nthr; ithr++) {
            f(ithr, nthr);
        }
        threadpool_utils::activate_threadpool(tp);
    } else {
        // Pass `f` by reference to avoid copy of the std::function. Pass rest
        // by copy to satisfy asynchronous threadpool runtime since it's cheap.
        auto itt_body = [=](int ithr, int nthr,
                                const std::function<void(int, int)> &fn) {
            bool is_master = threadpool_utils::get_active_threadpool() == tp;
            if (!is_master && itt_enable) {
                itt::primitive_task_start(
                        task_primitive_kind, task_primitive_log_kind);
                itt::primitive_add_metadata_and_id(task_primitive_info,
                        task_primitive_log_kind, task_primitive_itt_id);
            }
            fn(ithr, nthr);
            if (!is_master && itt_enable) {
                itt::primitive_task_end(task_primitive_log_kind);
            }
        };
        // Asynchronous threadpools may outlive this stack frame, so `f` must be
        // captured by copy. Synchronous ones block inside `parallel_for`, so
        // capturing by reference avoids copying the std::function.
        const bool is_async = tp->get_flags()
                & dnnl::threadpool_interop::threadpool_iface::ASYNCHRONOUS;
        if (is_async)
            tp->parallel_for(
                    nthr, [=](int ithr, int nthr) { itt_body(ithr, nthr, f); });
        else
            tp->parallel_for(
                    nthr, [&](int ithr, int nthr) { itt_body(ithr, nthr, f); });
    }
#endif
#endif
}

} // namespace impl
} // namespace dnnl
