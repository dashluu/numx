#pragma once
#include "optim.h"

namespace nx::optim {
    class SGD : public Optimizer {
    private:
        std::unordered_map<ArrayId, Array> m_v;
        float m_momentum;
        float m_weight_decay;
        float m_dampening;
        bool m_nesterov;
        bool m_initialized = false;

    public:
        SGD(float learning_rate, float momentum = 0.0f, float weight_decay = 0.0f, float dampening = 0.0f, bool nesterov = false) : Optimizer(learning_rate), m_momentum(momentum), m_weight_decay(weight_decay), m_dampening(dampening), m_nesterov(nesterov) {}
        void forward() override;
    };
} // namespace nx::optim