#include "random.h"

namespace nx::random {
    Array kaiming_uniform(const ShapeView &view, DtypePtr dtype, const std::string &device_name) {
        if (!dtype->is_float()) {
            throw IncompatDtypeForRandomFunction("kaiming_uniform", "float", dtype->str());
        }

        auto [fan_in, fan_out] = compute_fan_in_and_fan_out(view);
        float low = -std::sqrt(6.0f / fan_in);
        float high = std::sqrt(6.0f / fan_in);
        return uniform(view, low, high, dtype, device_name);
    }
} // namespace nx::random