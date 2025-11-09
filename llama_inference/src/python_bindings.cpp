#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include "inference.h"

namespace py = pybind11;

PYBIND11_MODULE(llama_inference, m) {
    m.doc() = "LLaMA-7B C++/CUDA Inference Engine";
    
    // SamplingParams
    py::class_<SamplingParams>(m, "SamplingParams")
        .def(py::init<>())
        .def_readwrite("temperature", &SamplingParams::temperature)
        .def_readwrite("top_k", &SamplingParams::top_k)
        .def_readwrite("top_p", &SamplingParams::top_p)
        .def_readwrite("greedy", &SamplingParams::greedy);
    
    // LlamaInference
    py::class_<LlamaInference>(m, "LlamaInference")
        .def(py::init<>())
        .def("load", &LlamaInference::load,
             "Load model and tokenizer",
             py::arg("model_path"), py::arg("tokenizer_path"), py::arg("max_seq_len") = 2048)
        .def("generate", &LlamaInference::generate,
             "Generate text from prompt",
             py::arg("prompt"), py::arg("params"), py::arg("max_tokens") = 512)
        .def("get_logits", &LlamaInference::get_logits,
             "Get logits for a token at position",
             py::arg("token_id"), py::arg("position"))
        .def("reset_kv_cache", &LlamaInference::reset_kv_cache,
             "Reset KV cache");
}

