#pragma once

#include "bind.h"

namespace nx::bind {
    struct PyOptimizer : nxo::Optimizer {
        NB_TRAMPOLINE(nxo::Optimizer, 1);

        void init_single(nxn::Parameter &param, nxn::ParameterStatePtr state) override {
            NB_OVERRIDE_PURE(init_single, param, state);
        }

        void apply_single(nxn::Parameter &param, nxc::Array &grad, nxn::ParameterStatePtr state) override {
            NB_OVERRIDE_PURE(apply_single, param, grad, state);
        }
    };
} // namespace nx::bind