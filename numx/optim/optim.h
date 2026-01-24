#pragma once

#include "../core/functional.h"
#include "../nn/parameter.h"
#include "../nn/parameter_state.h"

namespace nx::optim {
    using namespace nx::core;
    using namespace nx::nn;

    class Optimizer {
    protected:
        float m_learning_rate;
        ParameterVector m_params;
        ArrayVector m_grads;

    public:
        explicit Optimizer(float learning_rate) : m_learning_rate(learning_rate) {}
        Optimizer(const Optimizer &) = delete;
        Optimizer(Optimizer &&) noexcept = delete;
        virtual ~Optimizer() = default;
        Optimizer &operator=(const Optimizer &) = delete;
        Optimizer &operator=(Optimizer &&) noexcept = delete;
        virtual void init_single(Parameter &param, ParameterStatePtr state) = 0;
        virtual void apply_single(Parameter &param, Array &grad, ParameterStatePtr state) = 0;
        void update(const ParameterVector &params, const ParameterStatePtrVector &states);
    };
} // namespace nx::optim