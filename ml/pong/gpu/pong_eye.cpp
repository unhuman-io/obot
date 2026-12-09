// pong-eye: the pong player's eye on the GPU of a Jetson Orin, with TensorRT 10.
//
// Talked to like obot-segd (rt/gpu), which is for TensorRT 7: a request on its input is
// {u32 size of what follows, u32 kind, ...}, the answer on its output {u32 size of what
// follows, u32 status (0 = done), ...}. It ends when its input does.
//
//   1  setup    text eye.bin, text (ignored)  ->  i32 width, height, columns, rows, maps
//   3  numbers  width x height x 3 bytes BGR  ->  f32 for each map, row and column
//
// eye.bin (training/gpu.py) is a row of convolutions with a ReLU between them: i32 width,
// height, layers; for each i32 in, out, kernel, stride, padding, then f32 weights and bias.
// The robot's image has TensorRT without its ONNX reader, so the network is put together here.

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "pong-eye: %s\n", message);
    }
};
Logger g_logger;

bool read_all(int fd, void* to, std::size_t n) {
    auto* p = static_cast<uint8_t*>(to);
    while (n > 0) {
        const ssize_t got = ::read(fd, p, n);
        if (got == 0 || (got < 0 && errno != EINTR)) return false;
        if (got > 0) {
            p += got;
            n -= static_cast<std::size_t>(got);
        }
    }
    return true;
}

bool write_all(int fd, const void* from, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(from);
    while (n > 0) {
        const ssize_t put = ::write(fd, p, n);
        if (put < 0 && errno != EINTR) return false;
        if (put > 0) {
            p += put;
            n -= static_cast<std::size_t>(put);
        }
    }
    return true;
}

struct Eye {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    void *gpu_in = nullptr, *gpu_out = nullptr;
    int32_t width = 0, height = 0, columns = 0, rows = 0, maps = 0;
    std::vector<float> in, out;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        int32_t head[3];
        if (!f.read(reinterpret_cast<char*>(head), sizeof head)) return false;
        width = head[0];
        height = head[1];
        if (width < 8 || width > 4096 || height < 8 || height > 4096 || head[2] < 1 || head[2] > 32) return false;
        std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(g_logger));
        if (!builder) return false;
        std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
        nvinfer1::ITensor* x =
            network->addInput("picture", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 3, height, width}});
        std::vector<std::vector<float>> keep;  // the weights have to last until the engine is built
        keep.reserve(static_cast<std::size_t>(head[2]) * 2);
        int32_t before = 3;
        for (int k = 0; k < head[2]; k++) {
            int32_t c[5];  // in, out, kernel, stride, padding
            if (!f.read(reinterpret_cast<char*>(c), sizeof c) || c[0] != before || c[1] < 1 || c[1] > 1024 ||
                c[2] < 1 || c[2] > 15 || c[3] < 1 || c[3] > 8 || c[4] < 0 || c[4] > 8) {
                return false;
            }
            before = c[1];
            keep.emplace_back(static_cast<std::size_t>(c[0]) * c[1] * c[2] * c[2]);
            std::vector<float>& w = keep.back();
            keep.emplace_back(static_cast<std::size_t>(c[1]));
            std::vector<float>& b = keep.back();
            if (!f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * 4)) ||
                !f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size() * 4))) {
                return false;
            }
            auto* conv = network->addConvolutionNd(
                *x, c[1], nvinfer1::Dims{2, {c[2], c[2]}},
                nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w.data(), static_cast<int64_t>(w.size())},
                nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b.data(), static_cast<int64_t>(b.size())});
            conv->setStrideNd(nvinfer1::Dims{2, {c[3], c[3]}});
            conv->setPaddingNd(nvinfer1::Dims{2, {c[4], c[4]}});
            x = conv->getOutput(0);
            if (k + 1 < head[2]) x = network->addActivation(*x, nvinfer1::ActivationType::kRELU)->getOutput(0);
        }
        x->setName("maps");
        network->markOutput(*x);
        const nvinfer1::Dims d = x->getDimensions();
        maps = static_cast<int32_t>(d.d[1]);
        rows = static_cast<int32_t>(d.d[2]);
        columns = static_cast<int32_t>(d.d[3]);
        std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
        std::unique_ptr<nvinfer1::IHostMemory> blob(builder->buildSerializedNetwork(*network, *config));
        if (!blob) return false;
        runtime.reset(nvinfer1::createInferRuntime(g_logger));
        engine.reset(runtime ? runtime->deserializeCudaEngine(blob->data(), blob->size()) : nullptr);
        context.reset(engine ? engine->createExecutionContext() : nullptr);
        in.resize(static_cast<std::size_t>(3) * height * width);
        out.resize(static_cast<std::size_t>(maps) * rows * columns);
        return context && cudaStreamCreate(&stream) == 0 && cudaMalloc(&gpu_in, in.size() * 4) == 0 &&
               cudaMalloc(&gpu_out, out.size() * 4) == 0 && context->setTensorAddress("picture", gpu_in) &&
               context->setTensorAddress("maps", gpu_out);
    }

    bool look(const uint8_t* bgr) {
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        for (std::size_t c = 0; c < 3; c++) {
            float* plane = in.data() + c * pixels;
            for (std::size_t p = 0; p < pixels; p++)
                plane[p] = bgr[p * 3 + c] * (5.0f / 255.0f) - 0.5f;  // (x - 0.1) * 5
        }
        return cudaMemcpy(gpu_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice) == 0 &&
               context->enqueueV3(stream) && cudaStreamSynchronize(stream) == 0 &&
               cudaMemcpy(out.data(), gpu_out, out.size() * 4, cudaMemcpyDeviceToHost) == 0;
    }
};

}  // namespace

int main() {
    Eye eye;
    std::vector<uint8_t> request;
    for (;;) {
        uint32_t head[2];
        if (!read_all(0, head, 8)) return 0;
        if (head[0] < 4 || head[0] > (64u << 20)) return 1;
        request.resize(head[0] - 4);
        if (!read_all(0, request.data(), request.size())) return 0;
        bool ok = false;
        const void* answer = nullptr;
        std::size_t size = 0;
        int32_t shape[5];
        if (head[1] == 1 && !eye.context && request.size() >= 4) {
            uint32_t n = 0;
            std::memcpy(&n, request.data(), 4);
            ok = n <= request.size() - 4 && eye.load(std::string(reinterpret_cast<char*>(request.data()) + 4, n));
            const int32_t s[5] = {eye.width, eye.height, eye.columns, eye.rows, eye.maps};
            std::memcpy(shape, s, sizeof s);
            answer = shape;
            size = sizeof shape;
        } else if (head[1] == 3 && eye.context && request.size() == eye.in.size()) {
            ok = eye.look(request.data());
            answer = eye.out.data();
            size = eye.out.size() * 4;
        }
        if (!ok) size = 0;
        const uint32_t out[2] = {static_cast<uint32_t>(size + 4), ok ? 0u : 1u};
        if (!write_all(1, out, 8) || !write_all(1, answer, size)) return 0;
    }
}
