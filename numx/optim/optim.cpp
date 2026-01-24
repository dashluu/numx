#include "optim.h"

namespace nx::optim {
    void Optimizer::update(const ParameterVector &params, const ParameterStatePtrVector &states) {
        // Clear and reserve storage for parameters and gradients
        m_params.clear();
        m_grads.clear();
        m_params.reserve(params.size());
        m_grads.reserve(params.size());

        // Extract gradients from parameters and validate
        for (auto &param : params) {
            auto grad = param.get_grad();

            // Ensure gradient exists for each parameter
            if (!grad) {
                throw std::invalid_argument(std::format("Array {} has no gradient for optimizer.", param.get_id().str()));
            }

            // Detach parameters and gradients to prevent gradient flow
            m_params.push_back(param.detach());
            m_grads.push_back(grad.value().detach());
        }

        // Apply optimizer-specific updates to each parameter
        if (states.empty()) {
            // No optimizer state (stateless optimizers)
            for (size_t i = 0; i < m_params.size(); i++) {
                apply_single(m_params[i], m_grads[i], nullptr);
            }
        } else {
            // Use optimizer state for momentum/acceleration-based methods
            for (size_t i = 0; i < m_params.size(); i++) {
                init_single(m_params[i], states[i]);
            }

            for (size_t i = 0; i < m_params.size(); i++) {
                apply_single(m_params[i], m_grads[i], states[i]);
            }
        }

        // Evaluate all parameters to finalize updates
        for (Array &param : m_params) {
            param.eval();
        }
    }
} // namespace nx::optim