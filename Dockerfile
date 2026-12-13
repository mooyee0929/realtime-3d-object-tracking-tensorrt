# TensorRT 8.6 + CUDA 12.1 base (NGC 23.06). Build: docker build -t rt3d .
# Run:   docker run --gpus all -v $PWD/data:/work/data -v $PWD/engines:/work/engines rt3d \
#          ./build/track run --video data/demo.mp4 --backend trt --model engines/rtdetr_r18vd_fp16.engine --out data/out.mp4
FROM nvcr.io/nvidia/tensorrt:23.06-py3

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake libeigen3-dev ffmpeg git && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir onnxruntime-gpu && pip install --no-cache-dir -e .[dev]

COPY . .
# Headers and the TensorRT libraries come with the base image; ONNX Runtime from the wheel.
RUN ORT_LIB=$(python -c 'import onnxruntime, glob, os; print(glob.glob(os.path.join(os.path.dirname(onnxruntime.__file__), "capi", "libonnxruntime.so*"))[0])') && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRT3D_WITH_TRT=ON -DTRT_ROOT=/usr \
      -DRT3D_WITH_ORT=ON -DORT_LIB="$ORT_LIB" && \
    cmake --build build -j && ln -s build build-gpu && (cd build && ctest --output-on-failure)
CMD ["bash"]
