#pragma once

#include "../core/functional.h"
#include "../nn/parameter.h"

namespace nx::optim {
    using namespace nx::core;
    using namespace nx::nn;

    class Optimizer {
    protected:
        float m_learning_rate;
        ArrayVector m_params;
        ArrayVector m_grads;

    public:
        explicit Optimizer(float learning_rate) : m_learning_rate(learning_rate) {}
        Optimizer(const Optimizer &) = delete;
        Optimizer(Optimizer &&) noexcept = delete;
        virtual ~Optimizer() = default;
        Optimizer &operator=(const Optimizer &) = delete;
        Optimizer &operator=(Optimizer &&) noexcept = delete;
        virtual void forward() = 0;
        void update(const ParameterPtrVector &params);
    };

    class GradientDescent : public Optimizer {
    public:
        explicit GradientDescent(float learning_rate = 1e-3) : Optimizer(learning_rate) {}
        void forward() override;
    };
} // namespace nx::optim