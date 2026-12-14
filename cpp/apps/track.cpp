// Real-time camera 3-D multi-object tracking.
//
//   track run --video x.mp4 --backend {onnx,trt} --model M [--out demo.mp4]
//   track run --images <dir of frames> --calib calib.txt --oxts oxts.txt --backend trt --model M
//
// Pipeline (one thread per stage, bounded queues in between):
//   reader (ffmpeg pipe or image files) -> detector (C++ preprocess + backend + postprocess)
//   -> lifting + tracking + rendering (main thread) -> ffmpeg encoder or PNG frames.
// With --realtime the reader drops the oldest frame when the detector falls behind, which is
// what a live camera needs; offline runs keep every frame.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rt3d/bev_render.hpp"
#include "rt3d/bounded_queue.hpp"
#include "rt3d/detector.hpp"
#include "rt3d/image.hpp"
#include "rt3d/kitti_io.hpp"
#include "rt3d/lifting.hpp"
#include "rt3d/postprocess.hpp"
#include "rt3d/tracker.hpp"

using namespace rt3d;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
  std::string video, images, image_list, calib, oxts, backend = "trt", model, out, out_dir, kitti_out,
      dets_out;
  std::string ep = "cpu";  // ONNX Runtime execution provider: cpu | coreml
  double dets_thr = 0.1;  // detections written to --dets-out (tracking still uses score_thr)
  std::string label_map = "coco";  // coco (pretrained) | kitti (fine-tuned 3-class model)
  std::string motion = "cv";
  std::string lift = "ground";  // ground | height | fused
  double fps = 10.0, score_thr = 0.4, cam_height = 1.65, pitch = 0.0;
  int max_frames = -1, threads = 0;
  bool realtime = false;
  bool device_pre = false, cuda_graph = false;  // TensorRT fast path (see Detector::infer_image)
};

struct Frame {
  int index;
  ImageU8 img;
  Clock::time_point captured;
};

struct DetFrame {
  Frame frame;
  std::vector<Box2D> boxes;
  double detect_ms;
};

// Maps detector labels to tracker classes: 0 car, 1 pedestrian, 2 cyclist; -1 = ignore.
int tracker_class(const std::string& map, int label) {
  if (map == "kitti") return label <= 2 ? label : -1;
  switch (label) {  // COCO-80 indices
    case 2: case 5: case 7: return 0;  // car, bus, truck
    case 0: return 1;                  // person
    case 1: case 3: return 2;          // bicycle, motorcycle
    default: return -1;
  }
}

bool probe_video(const std::string& path, int& w, int& h) {
  const std::string cmd = "ffprobe -v error -select_streams v:0 -show_entries stream=width,height "
                          "-of csv=p=0:s=x \"" + path + "\"";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return false;
  const int n = std::fscanf(p, "%dx%d", &w, &h);
  pclose(p);
  return n == 2;
}

std::vector<std::string> list_images(const std::string& dir) {
  std::vector<std::string> out;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n.size() > 4 && (n.ends_with(".png") || n.ends_with(".jpg"))) out.push_back(dir + "/" + n);
    }
    closedir(d);
  }
  std::sort(out.begin(), out.end());
  return out;
}

void usage() {
  std::cerr << "usage: track run (--video F | --images DIR | --image-list F) --backend {onnx,trt} --model M\n"
               "       [--ep cpu|coreml]  (ONNX Runtime execution provider, --backend onnx)\n"
               "       (--image-list: one path or <archive.zip>::<member> per line, in frame order)\n"
               "       [--calib KITTI_CALIB] [--oxts KITTI_OXTS] [--fps 10] [--out demo.mp4 |\n"
               "       --out-dir DIR] [--label-map coco|kitti] [--motion cv|ctrv] [--realtime]\n"
               "       [--lift ground|height|fused] [--device-preprocess] [--cuda-graph]\n"
               "       [--max-frames N] [--score-thr 0.4] [--cam-height 1.65] [--pitch 0]\n"
               "       [--kitti-out results.txt]  (KITTI tracking format, for TrackEval)\n"
               "       [--dets-out dets.txt --dets-thr 0.1]  (raw detections, for track_dets)\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::strcmp(argv[1], "run") != 0) {
    usage();
    return 2;
  }
  Args a;
  for (int i = 2; i < argc; ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
      return argv[++i];
    };
    const std::string k = argv[i];
    if (k == "--video") a.video = next();
    else if (k == "--images") a.images = next();
    else if (k == "--image-list") a.image_list = next();
    else if (k == "--calib") a.calib = next();
    else if (k == "--oxts") a.oxts = next();
    else if (k == "--backend") a.backend = next();
    else if (k == "--model") a.model = next();
    else if (k == "--ep") a.ep = next();
    else if (k == "--out") a.out = next();
    else if (k == "--out-dir") a.out_dir = next();
    else if (k == "--kitti-out") a.kitti_out = next();
    else if (k == "--dets-out") a.dets_out = next();
    else if (k == "--dets-thr") a.dets_thr = std::stod(next());
    else if (k == "--label-map") a.label_map = next();
    else if (k == "--motion") a.motion = next();
    else if (k == "--lift") a.lift = next();
    else if (k == "--fps") a.fps = std::stod(next());
    else if (k == "--score-thr") a.score_thr = std::stod(next());
    else if (k == "--cam-height") a.cam_height = std::stod(next());
    else if (k == "--pitch") a.pitch = std::stod(next());
    else if (k == "--max-frames") a.max_frames = std::stoi(next());
    else if (k == "--threads") a.threads = std::stoi(next());
    else if (k == "--realtime") a.realtime = true;
    else if (k == "--device-preprocess") a.device_pre = true;
    else if (k == "--cuda-graph") a.cuda_graph = a.device_pre = true;
    else {
      usage();
      return 2;
    }
  }
  const int n_sources = !a.video.empty() + !a.images.empty() + !a.image_list.empty();
  if (n_sources != 1 || a.model.empty()) {
    usage();
    return 2;
  }

  try {
    PinholeCamera cam = a.calib.empty() ? PinholeCamera{} : read_kitti_calib(a.calib);
    cam.height_above_ground = a.cam_height;
    cam.pitch = a.pitch;
    std::vector<Pose2> poses;
    if (!a.oxts.empty()) poses = read_oxts_poses(a.oxts);

    auto det = make_detector(a.backend, a.model, a.threads, a.ep);
    std::cerr << "backend " << det->name() << "\n";
    if (a.device_pre && !det->has_device_preprocess())
      throw std::runtime_error(det->name() + " has no device preprocessing");
    DeviceOptions dopt;
    dopt.cuda_graph = a.cuda_graph;
    det->set_device_options(dopt);

    BoundedQueue<Frame> q_frames(4);
    BoundedQueue<DetFrame> q_dets(4);

    // Stage 1: reader.
    std::thread reader([&] {
      int idx = 0;
      if (!a.video.empty()) {
        int w = 0, h = 0;
        if (!probe_video(a.video, w, h)) {
          std::cerr << "ffprobe failed for " << a.video << "\n";
          q_frames.close();
          return;
        }
        const std::string cmd = "ffmpeg -v error -i \"" + a.video + "\" -f rawvideo -pix_fmt rgb24 -";
        FILE* p = popen(cmd.c_str(), "r");
        const size_t bytes = static_cast<size_t>(w) * h * 3;
        while (p && (a.max_frames < 0 || idx < a.max_frames)) {
          Frame f{idx, {}, {}};
          f.img.width = w;
          f.img.height = h;
          f.img.data.resize(bytes);
          if (std::fread(f.img.data.data(), 1, bytes, p) != bytes) break;
          f.captured = Clock::now();
          ++idx;
          if (!q_frames.push(std::move(f), a.realtime)) break;
        }
        if (p) pclose(p);
      } else {
        std::vector<std::string> paths;
        if (!a.image_list.empty()) {
          std::ifstream lf(a.image_list);
          std::string line;
          while (std::getline(lf, line))
            if (!line.empty()) paths.push_back(line);
        } else {
          paths = list_images(a.images);
        }
        for (const auto& path : paths) {
          if (a.max_frames >= 0 && idx >= a.max_frames) break;
          Frame f{idx++, load_rgb(path), Clock::now()};
          if (!q_frames.push(std::move(f), a.realtime)) break;
        }
      }
      q_frames.close();
    });

    // Stage 2: detector.
    std::thread detector([&] {
      const int W = det->input_w(), H = det->input_h();
      std::vector<float> in(3 * static_cast<size_t>(W) * H),
          logits(static_cast<size_t>(det->num_queries()) * det->num_classes()),
          boxes(static_cast<size_t>(det->num_queries()) * 4);
      while (auto f = q_frames.pop()) {
        const auto t0 = Clock::now();
        if (a.device_pre) {
          det->infer_image(f->img, logits.data(), boxes.data(), nullptr);
        } else {
          preprocess_bilinear_chw(f->img, W, H, in.data());
          det->infer(in.data(), logits.data(), boxes.data(), nullptr);
        }
        auto b = postprocess_rtdetr(logits.data(), boxes.data(), det->num_queries(),
                                    det->num_classes(), f->img.width, f->img.height, 100,
                                    static_cast<float>(a.dets_out.empty()
                                                           ? a.score_thr
                                                           : std::min(a.score_thr, a.dets_thr)));
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!q_dets.push(DetFrame{std::move(*f), std::move(b), ms})) break;
      }
      q_dets.close();
    });

    // Stage 3: lifting, tracking, rendering, output.
    TrackerParams tp;
    tp.model = a.motion == "ctrv" ? MotionModel::CTRV : MotionModel::ConstantVelocity;
    MultiObjectTracker tracker(tp);
    LiftParams lift_params;
    lift_params.method = a.lift == "height" ? LiftMethod::HeightPrior
                         : a.lift == "fused" ? LiftMethod::Fused
                                             : LiftMethod::GroundPlane;
    std::unique_ptr<BevRenderer> bev;  // created at the first frame, square with its height
    FILE* enc = nullptr;
    int enc_w = 0, enc_h = 0;
    std::unique_ptr<std::ofstream> kitti_file, dets_file;
    if (!a.dets_out.empty()) dets_file = std::make_unique<std::ofstream>(a.dets_out);
    if (!a.kitti_out.empty()) kitti_file = std::make_unique<std::ofstream>(a.kitti_out);
    int n = 0;
    std::vector<double> e2e;
    while (auto d = q_dets.pop()) {
      const Pose2 pose = d->frame.index < static_cast<int>(poses.size()) ? poses[d->frame.index] : Pose2{};
      std::vector<Detection> dets3d;
      std::vector<const Box2D*> det_box;  // 2-D box behind each lifted detection
      ImageU8 cam_img = d->frame.img;
      for (const auto& b : d->boxes) {
        const int cls = tracker_class(a.label_map, b.label);
        if (cls < 0) continue;
        if (dets_file)
          *dets_file << format_kitti_detection(d->frame.index, cls, b.x1, b.y1, b.x2, b.y2, b.score)
                     << "\n";
        if (b.score < a.score_thr) continue;
        draw_rect(cam_img, static_cast<int>(b.x1), static_cast<int>(b.y1), static_cast<int>(b.x2),
                  static_cast<int>(b.y2), {255, 255, 0}, 2);
        const auto l = lift_box_with(cam, b.x1, b.y1, b.x2, b.y2, cls, 2.0, lift_params);
        if (l) {
          dets3d.push_back({l->ground, l->cov, cls, b.score});
          det_box.push_back(&b);
        }
      }
      const auto tracks = tracker.step(dets3d, 1.0 / a.fps, pose);
      if (kitti_file) {
        for (const auto& t : tracks) {
          if (t.det_index < 0) continue;  // the 2-D benchmark needs a box: skip coasting tracks
          const Box2D& b = *det_box[t.det_index];
          *kitti_file << format_kitti_track_row({d->frame.index, t.id, t.cls, b.x1, b.y1, b.x2,
                                                 b.y2, b.score, pose.apply_inverse(t.pos)},
                                                cam)
                      << "\n";
        }
      }
      const double lat =
          std::chrono::duration<double, std::milli>(Clock::now() - d->frame.captured).count();
      e2e.push_back(lat);

      if (!a.out.empty() || !a.out_dir.empty()) {
        if (!bev) bev = std::make_unique<BevRenderer>(std::max(cam_img.height, 360), 60.0);
        ImageU8 panel = bev->render(tracks, pose);
        ImageU8 frame = hconcat(cam_img, panel);
        std::ostringstream txt;
        txt.precision(1);
        txt << std::fixed << "DET " << d->detect_ms << " MS  E2E " << lat << " MS  TRACKS "
            << tracks.size();
        draw_text(frame, 10, 10, txt.str(), {255, 255, 255}, 3);
        if (!a.out_dir.empty()) {
          char name[64];
          std::snprintf(name, sizeof(name), "/%06d.png", d->frame.index);
          save_png(a.out_dir + name, frame);
        } else {
          if (enc && (frame.width != enc_w || frame.height != enc_h))
            frame = resize_nearest(frame, enc_w, enc_h);  // inputs of varying size
          if (!enc) {
            enc_w = frame.width;
            enc_h = frame.height;
            std::ostringstream cmd;
            cmd << "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s " << frame.width << "x"
                << frame.height << " -r " << a.fps
                << " -i - -c:v libx264 -pix_fmt yuv420p -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' \""
                << a.out << "\"";
            enc = popen(cmd.str().c_str(), "w");
          }
          if (enc) std::fwrite(frame.data.data(), 1, frame.data.size(), enc);
        }
      }
      ++n;
    }
    reader.join();
    detector.join();
    if (enc) pclose(enc);
    if (!e2e.empty()) {
      std::sort(e2e.begin(), e2e.end());
      std::cerr << "frames " << n << ", end-to-end latency p50 " << e2e[e2e.size() / 2]
                << " ms, p99 " << e2e[std::min(e2e.size() - 1, e2e.size() * 99 / 100)]
                << " ms, dropped " << q_frames.dropped() << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
