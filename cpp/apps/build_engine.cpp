// build_engine --onnx m.onnx --engine m_fp16.engine --precision fp16
// build_engine --onnx m.onnx --engine m_int8.engine --precision int8 \
//              --calib-list data/coco/calib_files.txt --calib-dir data/coco/val2017 \
//              --calib-cache engines/m.calib [--calib-count 300]
#include <cstring>
#include <fstream>
#include <iostream>

#include "rt3d/trt_builder.hpp"

int main(int argc, char** argv) {
  rt3d::EngineBuildOptions o;
  std::string list, dir;
  int count = -1;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    if (!std::strcmp(argv[i], "--onnx")) o.onnx_path = next();
    else if (!std::strcmp(argv[i], "--engine")) o.engine_path = next();
    else if (!std::strcmp(argv[i], "--precision")) o.precision = next();
    else if (!std::strcmp(argv[i], "--calib-list")) list = next();
    else if (!std::strcmp(argv[i], "--calib-dir")) dir = next();
    else if (!std::strcmp(argv[i], "--calib-cache")) o.calib_cache = next();
    else if (!std::strcmp(argv[i], "--calib-count")) count = std::stoi(next());
    else if (!std::strcmp(argv[i], "--workspace-mb")) o.workspace_mb = std::stoul(next());
    else if (!std::strcmp(argv[i], "--verbose")) o.verbose = true;
    else {
      std::cerr << "unknown argument " << argv[i] << "\n";
      return 2;
    }
  }
  if (o.onnx_path.empty() || o.engine_path.empty()) {
    std::cerr << "usage: build_engine --onnx X --engine Y [--precision fp32|fp16|int8] ...\n";
    return 2;
  }
  if (!list.empty()) {
    std::ifstream f(list);
    std::string name;
    while (std::getline(f, name))
      if (!name.empty() && (count < 0 || static_cast<int>(o.calib_images.size()) < count))
        o.calib_images.push_back(dir.empty() ? name : dir + "/" + name);
  }
  try {
    const double s = rt3d::build_engine(o);
    std::cout << "built " << o.engine_path << " (" << o.precision << ") in " << s << " s\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
