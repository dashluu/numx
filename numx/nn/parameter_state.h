#pragma once
#include "parameter.h"

namespace nx::nn {
    struct ParameterState {};
    using ParameterStatePtr = std::shared_ptr<ParameterState>;
    using ParameterStatePtrVector = std::vector<ParameterStatePtr>;

    struct ParameterVState : public ParameterState {
        Array v;
    };

    using ParameterVStatePtr = std::shared_ptr<ParameterVState>;
} // namespace nx::nn