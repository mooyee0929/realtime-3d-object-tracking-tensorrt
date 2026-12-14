# TensorRT 8.6 + CUDA 12.1 base (NGC 23.06). Build: docker build -t rt3d .
# Run:   docker run --gpus all -v $PWD/data:/work/data -v $PWD/engines:/work/engines rt3d \
#          ./build/track run --video data/demo.mp4 --backend trt --model engines/rtdetr_r18vd_fp16.engine --out data/out.mp4
# No GPU is needed to build the image: the CUDA kernels are compiled for fixed architectures and
# the unit tests run on the CPU. CI builds it on GitHub Actions (.github/workflows/docker.yml).
FROM nvcr.io/nvidia/tensorrt:23.06-py3

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake libeigen3-dev ffmpeg git curl zip unzip && rm -rf /var/lib/apt/lists/*

# ONNX Runtime C++ library from the official release; its headers are vendored in
# third_party/onnxruntime and must be the same version.
ARG ORT_VERSION=1.32.0
ARG ORT_SHA256=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
RUN curl -sSfL -o /tmp/ort.tgz \
      https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz && \
    echo "${ORT_SHA256}  /tmp/ort.tgz" | sha256sum -c - && \
    tar xzf /tmp/ort.tgz -C /opt && mv /opt/onnxruntime-linux-x64-${ORT_VERSION} /opt/onnxruntime && \
    rm /tmp/ort.tgz

WORKDIR /work
COPY pyproject.toml ./
COPY src ./src
# Python side (export, parity, evaluation). PyTorch's CUDA wheels bring their own CUDA runtime.
# The base image's pip (23.1) rejects wheels on the PyTorch index whose metadata names are not
# normalized ("inconsistent Name"), so upgrade it first.
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu126 && \
    pip install --no-cache-dir -e .[dev]

COPY . .
# Headers and the TensorRT libraries come with the base image.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DTRT_ROOT=/usr \
      -DRT3D_WITH_ORT=ON -DORT_LIB=/opt/onnxruntime/lib/libonnxruntime.so.${ORT_VERSION} && \
    cmake --build build -j4 && ln -s build build-gpu && (cd build && ctest --output-on-failure)
CMD ["bash"]
