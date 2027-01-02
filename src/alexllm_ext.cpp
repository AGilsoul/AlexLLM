#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include "tensor.h"
#include "tensor_util.h"
#include "cuda_util.h"

NB_MODULE(alexllm_ext, m)
{
    // Bind the Device enum
    nanobind::enum_<Device>(m, "Device")
        .value("CPU", Device::CPU)
        .value("GPU", Device::GPU);

    // Bind the OpGrads struct
    nanobind::class_<OpGrads>(m, "_OpGrads")
        .def(nanobind::init<Tensor, Tensor>(),
            nanobind::arg("dA"), nanobind::arg("dB"))
        .def_ro("dA", &OpGrads::dA)
        .def_ro("dB", &OpGrads::dB)    
        ;

    // Bind the Tensor class
    nanobind::class_<Tensor>(m, "_Tensor")
        .def(nanobind::init<std::vector<int64_t>, Device>(),
            nanobind::arg("shape"), nanobind::arg("device") = Device::CPU)
        .def_prop_ro("shape", &Tensor::shape)
        .def_prop_ro("strides", &Tensor::strides)
        .def_prop_ro("numel", &Tensor::numel)
        .def_prop_ro("offset", &Tensor::offset)
        .def_prop_ro("device", &Tensor::device)
        .def("to_host", &Tensor::toHost)
        .def("to_device", &Tensor::toDevice)
        .def("transpose", &Tensor::transpose,
            nanobind::arg("dim0"), nanobind::arg("dim1"))
        .def("expand", &Tensor::expand,
            nanobind::arg("new_shape"))
        .def("load", &Tensor::load,
            nanobind::arg("data"))
        .def("tolist", &Tensor::get)
        .def("__repr__", [](const Tensor& T) 
        { 
            if (T.device() == Device::CPU)
                return "_Tensor(shape=" + vectorInt64ToString(T.shape()) + ", device=CPU)";
            else
                return "_Tensor(shape=" + vectorInt64ToString(T.shape()) + ", device=GPU)";
        });

        
    // Bind the tensor util functions
    m.def("scalar_mul_tensor", &scalarMultTensor,
        nanobind::arg("x"), nanobind::arg("A"));
    m.def("add_tensors", &addTensors,
        nanobind::arg("A"), nanobind::arg("B"));
    m.def("add_tensors_grad", &addTensors_grad,
        nanobind::arg("grad"), nanobind::arg("A"), nanobind::arg("B"));
    m.def("sub_tensors", &subTensors,
        nanobind::arg("A"), nanobind::arg("B"));
    m.def("sub_tensors_grad", &subTensors_grad,
        nanobind::arg("grad"), nanobind::arg("A"), nanobind::arg("B"));
    m.def("mul_tensors", &mulTensors,
        nanobind::arg("A"), nanobind::arg("B"));
    m.def("mul_tensors_grad", &mulTensors_grad,
        nanobind::arg("grad"), nanobind::arg("A"), nanobind::arg("B"));
    m.def("div_tensors", &divTensors,
        nanobind::arg("A"), nanobind::arg("B"));
    m.def("div_tensors_grad", &divTensors_grad,
        nanobind::arg("grad"), nanobind::arg("A"), nanobind::arg("B"));
    m.def("matmul", &matMul,
        nanobind::arg("A"), nanobind::arg("B"));
    m.def("matmul_grad", &matMul_grad,
        nanobind::arg("grad"), nanobind::arg("A"), nanobind::arg("B"));
    m.def("sum_to_shape", &sumToShape,
        nanobind::arg("grad"), nanobind::arg("shape"));
    m.def("sum_dim", &sumDim,
        nanobind::arg("A"), nanobind::arg("dim"), nanobind::arg("keep_dim") = false);
    m.def("relu", &ReLU,
        nanobind::arg("A"));
    m.def("relu_grad", &ReLU_grad,
        nanobind::arg("grad"), nanobind::arg("A"));
    m.def("softmax", &softmax,
        nanobind::arg("A"));
    m.def("softmax_grad", &softmax_grad,
        nanobind::arg("grad"), nanobind::arg("Y"));
    m.def("cross_entropy", &crossEntropy,
        nanobind::arg("targets"), nanobind::arg("logits"));
    m.def("cross_entropy_grad", &crossEntropy_grad,
        nanobind::arg("targets"), nanobind::arg("logits"));
}
