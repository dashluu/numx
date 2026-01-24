#include "sgd.h"

namespace nx::optim {
    void SGD::init_single(Parameter &param, ParameterStatePtr state) {
        // Initialize velocity state for momentum-based updates
        ParameterVStatePtr v_state = std::static_pointer_cast<ParameterVState>(state);
        v_state->v = zeros_like(param);
        v_state->v.eval();
    }

    void SGD::apply_single(Parameter &param, Array &grad, ParameterStatePtr state) {
        ParameterVStatePtr v_state = std::static_pointer_cast<ParameterVState>(state);

        // Apply weight decay regularization
        if (m_weight_decay != 0.0f) {
            grad += m_weight_decay * param;
        }

        // Standard gradient descent without momentum
        if (m_momentum <= 0.0f) {
            param -= m_learning_rate * grad;
            return;
        }

        // Accumulate velocity with momentum decay
        // Prevent the state from being a part of the computational graph
        Array v = m_momentum * v_state->v.detach();
        Array w;

        // Apply dampening to reduce initial momentum effect
        if (m_dampening > 0.0f) {
            v += (1 - m_dampening) * grad;
        } else {
            v += grad;
        }

        // Nesterov accelerated gradient: look ahead before applying momentum
        if (m_nesterov) {
            w = m_momentum * v + grad;
        } else {
            w = v;
        }

        // Apply parameter update
        param -= m_learning_rate * w;
    }

} // namespace nx::optim