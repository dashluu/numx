#include "array.h"
#include "module.h"
#include "optim.h"
#include "random.h"

NB_MODULE(numx, m) {
    auto m_core = m.def_submodule("core", "Core module");
    auto m_random = m.def_submodule("random", "Random module");
    auto m_nn = m.def_submodule("nn", "Neural network module");
    auto m_optim = m.def_submodule("optim", "Optimization module");
    auto m_profiler = m.def_submodule("profiler", "Profiler module");

    // Dtype class and operations
    nb::enum_<nxp::DtypeCategory>(m_core, "DtypeCategory")
        .value("BOOL", nxp::DtypeCategory::Bool)
        .value("INT", nxp::DtypeCategory::Int)
        .value("FLOAT", nxp::DtypeCategory::Float);

    nb::class_<nxp::Dtype>(m_core, "Dtype")
        .def_prop_ro("name", &nxp::Dtype::get_name_str, "Get data type's name as string")
        .def_prop_ro("size", &nxp::Dtype::get_size, "Get data type's size in bytes")
        .def_prop_ro("category", &nxp::Dtype::get_category, "Get data type's category")
        .def_prop_ro("is_float", &nxp::Dtype::is_float, "Check if data type is float")
        .def_prop_ro("is_int", &nxp::Dtype::is_int, "Check if data type is integer")
        .def_prop_ro("is_bool", &nxp::Dtype::is_bool, "Check if data type is boolean")
        .def("__str__", &nxp::Dtype::str, "String representation of dtype");

    // Derived dtype classes
    nb::class_<nxp::F32, nxp::Dtype>(m_core, "F32", "32-bit floating point dtype");
    nb::class_<nxp::I32, nxp::Dtype>(m_core, "I32", "32-bit integer dtype");
    nb::class_<nxp::BoolDtype, nxp::Dtype>(m_core, "Bool", "Boolean dtype");

    // Global dtype instances
    m_core.attr("f32") = &nxp::f32;
    m_core.attr("i32") = &nxp::i32;
    m_core.attr("b8") = &nxp::b8;

    // Shape class
    nb::class_<nxp::Shape>(m_core, "Shape")
        .def_prop_ro("offset", &nxp::Shape::get_offset, "Get shape's offset")
        .def_prop_ro("view", &nxp::Shape::get_view, "Get shape's view")
        .def_prop_ro("stride", &nxp::Shape::get_stride, "Get shape's stride")
        .def_prop_ro("ndim", &nxp::Shape::get_ndim, "Get shape's number of dimensions")
        .def_prop_ro("numel", &nxp::Shape::get_numel, "Get shape's total number of elements")
        .def("__str__", &nxp::Shape::str, "String representation of shape");

    // Device class
    nb::enum_<nxp::DeviceType>(m_core, "DeviceType")
        .value("CPU", nxp::DeviceType::CPU)
        .value("MPS", nxp::DeviceType::MPS);

    nb::class_<nxp::Device>(m_core, "Device")
        .def_prop_ro("type", &nxp::Device::get_type, "Get device's type")
        .def_prop_ro("id", &nxp::Device::get_id, "Get device's ID")
        .def_prop_ro("name", &nxp::Device::get_name, "Get device's name")
        .def("__str__", &nxp::Device::str, "String representation of device");

    // Array class
    nb::class_<nxc::Array>(m_core, "Array")
        // Properties
        .def_prop_ro("id", [](const nxc::Array &array) { return array.get_id().str(); }, "Get array's ID")
        .def_prop_ro("shape", &nxc::Array::get_shape, "Get array's shape")
        .def_prop_ro("dtype", &nxc::Array::get_dtype, "Get array's data type")
        .def_prop_ro("device", &nxc::Array::get_device, "Get array's device")
        .def_prop_ro("grad", &nxc::Array::get_grad, "Get array's gradient")
        .def_prop_ro("ndim", &nxc::Array::get_ndim, "Get array's number of dimensions")
        .def_prop_ro("numel", &nxc::Array::get_numel, "Get array's total number of elements")
        .def_prop_ro("offset", &nxc::Array::get_offset, "Get array's offset")
        .def_prop_ro("view", &nxc::Array::get_view, "Get array's view")
        .def_prop_ro("stride", &nxc::Array::get_stride, "Get array's stride")
        .def_prop_ro("ptr", &nxc::Array::get_ptr, "Get array's raw data pointer")
        .def_prop_ro("itemsize", &nxc::Array::get_itemsize, "Get array's element size in bytes")
        .def_prop_ro("nbytes", &nxc::Array::get_nbytes, "Get array's total size in bytes")
        .def("size", &nxc::Array::get_size, "dim"_a, "Get array's number of elements in certain dimension")
        .def("__len__", [](const nxc::Array &array) { return array.get_size(0); }, "Get array's length, that is, the number of elements in the first dimension")
        .def_prop_ro("is_parameter", &nxc::Array::is_parameter, "Check if array is a parameter")
        .def_prop_ro("is_contiguous", &nxc::Array::is_contiguous, "Check if array is contiguous")
        .def_prop_rw("grad_enabled", &nxc::Array::is_grad_enabled, &nxc::Array::enable_grad, "enabled"_a, "Get/set array's gradient tracking, setter can only be used before compilation and forwarding, otherwise, there is no effect")

        // N-dimensional array
        .def("numpy", &nxb::array_to_numpy, nb::rv_policy::reference_internal, "Convert array to numpy array")
        .def("torch", &nxb::array_to_torch, nb::rv_policy::reference_internal, "Convert array to PyTorch tensor")
        // .def_static("from_torch", &nxb::array_from_torch, "tensor"_a, "Convert PyTorch tensor to array")
        .def("item", &nxb::item, "Get array's only value")
        .def("graph", &nxc::Array::graph_str, "Get array's computation graph representation")

        // Element-wise operations
        .def("__add__", &nxb::add, "rhs"_a, "Add two arrays element-wise")
        .def("__radd__", &nxb::add, "rhs"_a, "Add two arrays element-wise")
        .def("__sub__", &nxb::sub, "rhs"_a, "Subtract two arrays element-wise")
        .def("__rsub__", &nxb::sub, "rhs"_a, "Subtract two arrays element-wise")
        .def("__mul__", &nxb::mul, "rhs"_a, "Multiply two arrays element-wise")
        .def("__rmul__", &nxb::mul, "rhs"_a, "Multiply two arrays element-wise")
        .def("__truediv__", &nxb::div, "rhs"_a, "Divide two arrays element-wise")
        .def("__rtruediv__", &nxb::div, "rhs"_a, "Divide two arrays element-wise")
        .def("__iadd__", &nxb::iadd, "rhs"_a, "In-place add two arrays element-wise")
        .def("__isub__", &nxb::isub, "rhs"_a, "In-place subtract two arrays element-wise")
        .def("__imul__", &nxb::imul, "rhs"_a, "In-place multiply two arrays element-wise")
        .def("__itruediv__", &nxb::idiv, "rhs"_a, "In-place divide two arrays element-wise")
        .def("__matmul__", &nxc::Array::matmul, "rhs"_a, "Matrix multiply two arrays")
        .def("detach", &nxc::Array::detach, "Detach array from computation graph")
        .def("exp", &nxc::Array::exp, "in_place"_a = false, "Compute exponential of array elements")
        .def("log", &nxc::Array::log, "in_place"_a = false, "Compute natural logarithm of array elements")
        .def("sqrt", &nxc::Array::sqrt, "in_place"_a = false, "Compute square root of array elements")
        .def("sq", &nxc::Array::sq, "in_place"_a = false, "Compute square of array elements")
        .def("neg", &nxc::Array::neg, "in_place"_a = false, "Compute negative of array elements")
        .def("__neg__", &nxb::neg, "Compute negative of array elements")
        .def("recip", &nxc::Array::recip, "in_place"_a = false, "Compute reciprocal of array elements")

        // Comparison operations
        .def("__eq__", &nxb::eq, "rhs"_a, "Element-wise equality comparison")
        .def("__ne__", &nxb::neq, "rhs"_a, "Element-wise inequality comparison")
        .def("__lt__", &nxb::lt, "rhs"_a, "Element-wise less than comparison")
        .def("__gt__", &nxb::gt, "rhs"_a, "Element-wise greater than comparison")
        .def("__le__", &nxb::leq, "rhs"_a, "Element-wise less than or equal comparison")
        .def("__ge__", &nxb::geq, "rhs"_a, "Element-wise greater than or equal comparison")
        .def("minimum", &nxb::minimum, "rhs"_a, "Element-wise minimum comparison")
        .def("maximum", &nxb::maximum, "rhs"_a, "Element-wise maximum comparison")

        // Reduction operations
        .def("sum", &nxb::sum, "dims"_a = nxp::ShapeDims{}, "Sum array elements along specified dimensions")
        .def("mean", &nxb::mean, "dims"_a = nxp::ShapeDims{}, "Mean value along specified dimensions")
        .def("max", &nxb::max, "dims"_a = nxp::ShapeDims{}, "Maximum value along specified dimensions")
        .def("min", &nxb::min, "dims"_a = nxp::ShapeDims{}, "Minimum value along specified dimensions")
        .def("argmax", &nxb::argmax, "dims"_a = nxp::ShapeDims{}, "Indices of maximum values along specified dimensions")
        .def("argmin", &nxb::argmin, "dims"_a = nxp::ShapeDims{}, "Indices of minimum values along specified dimensions")

        // Shape operations
        .def("broadcast", &nxc::Array::broadcast, "view"_a, "Broadcast array to new shape")
        .def("broadcast_to", &nxc::Array::broadcast_to, "view"_a, "Broadcast array to target shape")
        .def("__getitem__", &nxb::slice, "index"_a, "Slice array along specified dimensions")
        .def("reshape", &nxc::Array::reshape, "view"_a, "Reshape array to new dimensions")
        .def("flatten", &nxb::flatten, "start_dim"_a = 0, "end_dim"_a = -1, "Flatten dimensions from start to end")
        .def("squeeze", &nxb::squeeze, "dims"_a = nxp::ShapeDims{}, "Remove single-dimensional entry from array")
        .def("unsqueeze", &nxb::unsqueeze, "dims"_a = nxp::ShapeDims{}, "Add single-dimensional entry to array")
        .def("permute", &nxb::permute, "dims"_a, "Permute array dimensions")
        .def("transpose", &nxb::transpose, "start_dim"_a = -2, "end_dim"_a = -1, "Transpose array dimensions")

        // Type operations
        .def("astype", &nxc::Array::astype, "dtype"_a, "Cast array to specified dtype")

        // Evaluation and backward
        .def("eval", &nxc::Array::eval, "Evaluate array and materialize values")
        .def("backward", &nxc::Array::backward, "Compute gradients through backpropagation")

        // String representation
        .def("__str__", &nxc::Array::str, "String representation of array");

    m_core.def("full", &nxb::full, "view"_a, "c"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array filled with specified value")
        .def("full_like", &nxb::full_like, "array"_a, "c"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array filled with specified value with same shape as the input array")
        .def("zeros", &nxc::zeros, "view"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array filled with zeros")
        .def("ones", &nxc::ones, "view"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array filled with ones")
        .def("arange", &nxc::arange, "view"_a, "start"_a, "step"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array with evenly spaced values")
        .def("zeros_like", &nxc::zeros_like, "array"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array of zeros with same shape as input")
        .def("ones_like", &nxc::ones_like, "array"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array of ones with same shape as input")
        .def("from_numpy", &nxb::array_from_numpy, "array"_a, "Convert numpy array to array");

    m_random.def("uniform", &nxb::uniform, "view"_a, "low"_a = 0.0, "high"_a = 1.0, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array with random values from a uniform distribution")
        .def("normal", &nxb::normal, "view"_a, "mean"_a = 0.0, "std"_a = 1.0, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array with random values from a normal distribution")
        .def("kaiming_uniform", &nxr::kaiming_uniform, "view"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Create a new array with random values from a Kaiming uniform distribution")
        .def("randint", &nxb::randint, "view"_a, "low"_a = 0, "high"_a = 10, "dtype"_a = &nxp::i32, "device"_a = nxp::default_device_name, "Create a new array with random integer values from a uniform distribution")
        .def("randbool", &nxb::randbool, "view"_a, "device"_a = nxp::default_device_name, "Create a new array with uniformly distributed random boolean values");

    m_nn.def("linear", &nxn::linear, "x"_a, "weight"_a, "Functional linear without bias");
    m_nn.def("linear_with_bias", &nxn::linear_with_bias, "x"_a, "weight"_a, "bias"_a, "Functional linear with bias");
    m_nn.def("relu", &nxn::relu, "x"_a, "ReLU activation function");
    m_nn.def("onehot", &nxn::onehot, "x"_a, "num_classes"_a = -1, "One-hot encode input array");
    m_nn.def("softmax", &nxn::softmax, "x"_a, "dim"_a = -1, "Compute softmax for input array");
    m_nn.def("cross_entropy_loss", &nxn::cross_entropy_loss, "x"_a, "y"_a, "Compute cross-entropy loss between input x and target y");

    nb::class_<nxn::ParameterState>(m_nn, "ParameterState")
        .def(nb::init<>(), "Parameter state");

    nb::class_<nxn::ParameterVState, nxn::ParameterState>(m_nn, "ParameterVState")
        .def_rw("v", &nxn::ParameterVState::v, "Parameter velocity")
        .def(nb::init<>(), "Parameter V-state");

    nb::class_<nxn::Parameter, nxc::Array>(m_nn, "Parameter")
        .def(nb::init<const nxp::ShapeView &, nxp::DtypePtr, const std::string &>(), "view"_a, "dtype"_a = &nxp::f32, "device"_a = nxp::default_device_name, "Module parameter")
        .def(nb::init<const nxc::Array &>(), "array"_a, "Module parameter");

    nb::class_<nxn::Module, nxb::PyModule>(m_nn, "Module")
        .def(nb::init(), "Base module")
        .def("add_parameter", &nxb::ModulePublicist::add_parameter, "param"_a, "Add parameter to module")
        // Tell Python not to free the objects in vector since they are pointers to valid objects inside Module
        // and Python does not know how to free it any way
        .def("parameters", &nxn::Module::get_parameters, nb::rv_policy::reference_internal, "Get module parameters")
        .def("forward", &nxn::Module::forward, "x"_a, "Forward pass through module")
        .def("__call__", &nxn::Module::operator(), "x"_a, "Forward pass through module");

    nb::class_<nxn::Linear, nxn::Module>(m_nn, "Linear")
        .def(nb::init<nxc::isize, nxc::isize, bool>(), "in_features"_a, "out_features"_a, "bias"_a = true, "Linear layer")
        .def_prop_ro("weight", &nxn::Linear::get_weight, "Get linear layer weight")
        .def_prop_ro("bias", &nxn::Linear::get_bias, "Get linear layer bias");

    nb::class_<nxo::Optimizer, nxb::PyOptimizer>(m_optim, "Optimizer")
        .def(nb::init<float>(), "lr"_a, "Base optimizer")
        .def("init_single", &nxo::Optimizer::init_single, "param"_a, "state"_a, "Initialize state for a single parameter")
        .def("apply_single", &nxo::Optimizer::apply_single, "param"_a, "grad"_a, "state"_a, "Update function for a single parameter")
        .def("update", &nxo::Optimizer::update, "params"_a, "states"_a, "Update module parameters");

    nb::class_<nxo::SGD, nxo::Optimizer>(m_optim, "SGD")
        .def(nb::init<float, float, float, float, bool>(), "lr"_a, "momentum"_a = 0.0, "weight_decay"_a = 0.0, "dampening"_a = 0.0, "nesterov"_a = false, "Stochastic Gradient Descent optimizer");

    m_profiler.def("enable_memory_profile", &nxf::enable_memory_profile, "Enable memory profiling");
    m_profiler.def("enable_device_memory_profile", &nxf::enable_device_memory_profile, "device_name"_a, "Enable device memory profiling");
    m_profiler.def("disable_memory_profile", &nxf::disable_memory_profile, "Disable memory profiling");
    m_profiler.def("disable_device_memory_profile", &nxf::disable_device_memory_profile, "device_name"_a, "Disable device memory profiling");
    m_profiler.def("print_memory_profile", &nxf::print_memory_profile, "Print memory profile to the console");
    m_profiler.def("print_device_memory_profile", &nxf::print_device_memory_profile, "device_name"_a, "Print device memory profile to the console");
    m_profiler.def("print_graph_profile", &nxf::print_graph_profile, "array"_a, "Print graph profile to the console");
    m_profiler.def("save_memory_profile", &nxf::save_memory_profile, "file_name"_a, "Save memory profile to a file");
    m_profiler.def("save_device_memory_profile", &nxf::save_device_memory_profile, "device_name"_a, "file_name"_a, "Save device memory profile to a file");
    m_profiler.def("save_graph_profile", &nxf::save_graph_profile, "array"_a, "file_name"_a, "Save graph profile to a file");
}
