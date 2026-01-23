#include "sgd.h"

namespace nx::optim {
    void SGD::forward() {
        if (!m_initialized) {
            // Initialize v's to 0's
            for (auto &param : m_params) {
                m_v[param.get_id()] = zeros_like(param);
            }

            m_initialized = true;
        }

        if (m_weight_decay != 0.0f) {
            for (size_t i = 0; i < m_params.size(); i++) {
                m_grads[i] += m_weight_decay * m_params[i];
            }
        }

        if (m_momentum <= 0.0f) {
            // Use regular GD if no momentum
            for (size_t i = 0; i < m_params.size(); i++) {
                m_params[i] -= m_learning_rate * m_grads[i];
            }

            return;
        }

        for (size_t i = 0; i < m_params.size(); i++) {
            ArrayId id = m_params[i].get_id();
            m_v[id] = m_momentum * m_v[id];

            if (m_dampening > 0.0f) {
                m_v[id] += (1 - m_dampening) * m_grads[i];
            }

            if (m_nesterov) {
                m_v[id] = m_momentum * m_v[id] + m_grads[i];
            }

            m_params[i] -= m_learning_rate * m_v[id];
        }
    }

} // namespace nx::optim