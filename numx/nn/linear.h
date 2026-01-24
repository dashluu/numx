#pragma once

#include "../random/random.h"
#include "functional.h"
#include "module.h"

namespace nx::nn {
    using namespace nx::random;

    class Linear : public Module {
    private:
        Array m_weight;
        Array m_bias;
        Parameter m_weight_param;
        Parameter m_bias_param;
        bool m_has_bias;

    public:
        Linear(isize in_features, isize out_features, bool has_bias = true) : m_has_bias(has_bias) {
            m_weight = kaiming_uniform({out_features, in_features});
            m_weight.eval();
            m_weight_param = Parameter(m_weight);
            add_parameter(m_weight_param);

            if (has_bias) {
                auto [fan_in, fan_out] = compute_fan_in_and_fan_out(m_weight_param);
                float bound = 1.0f / std::sqrt(fan_in);
                m_bias = uniform({out_features}, -bound, bound);
                m_bias.eval();
                m_bias_param = Parameter(m_bias);
                add_parameter(m_bias_param);
            }
        }

        ~Linear() = default;
        Parameter &get_weight() { return m_weight_param; }
        Parameter &get_bias() { return m_bias_param; }
        Array forward(const Array &x) override { return m_has_bias ? linear_with_bias(x, m_weight_param, m_bias_param) : linear(x, m_weight_param); }
    };
} // namespace nx::nn