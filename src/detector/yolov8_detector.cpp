#include "water_behavior_recognition/detector/yolov8_detector.h"
#include <algorithm>
#include <iostream>
#include <numeric>

namespace water_behavior {

// ============================================================
// Constructor
// ============================================================
YoloV8Detector::YoloV8Detector(const DetectorConfig& config) : config_(config) {
  // Create ONNX Runtime environment
  env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "yolov8_detector");

  // Session options
  session_options_ = std::make_unique<Ort::SessionOptions>();
  session_options_->SetIntraOpNumThreads(4);
  session_options_->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  // Try CUDA if requested
  if (config.device.find("cuda") != std::string::npos) {
    try {
      OrtCUDAProviderOptions cuda_options{};
      cuda_options.device_id = 0;
      session_options_->AppendExecutionProvider_CUDA(cuda_options);
      std::cout << "[YOLOv8] Using CUDA device " << config.device << std::endl;
    } catch (...) {
      std::cerr << "[YOLOv8] CUDA not available, falling back to CPU" << std::endl;
    }
  }

  // Load model
  std::wstring model_path_w(config.model_path.begin(), config.model_path.end());
  session_ = std::make_unique<Ort::Session>(*env_, model_path_w.c_str(), *session_options_);

  // Get input/output info
  Ort::AllocatorWithDefaultOptions allocator;

  // Input info
  size_t num_inputs = session_->GetInputCount();
  for (size_t i = 0; i < num_inputs; ++i) {
    auto name = session_->GetInputNameAllocated(i, allocator);
    input_names_.push_back(name.get());
  }

  // Output info
  size_t num_outputs = session_->GetOutputCount();
  for (size_t i = 0; i < num_outputs; ++i) {
    auto name = session_->GetOutputNameAllocated(i, allocator);
    output_names_.push_back(name.get());
  }

  // Get input shape
  auto input_type_info = session_->GetInputTypeInfo(0);
  auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
  input_shape_ = input_tensor_info.GetShape();

  if (input_shape_.size() == 4) {
    input_height_ = static_cast<int>(input_shape_[2]);
    input_width_ = static_cast<int>(input_shape_[3]);
  }

  std::cout << "[YOLOv8] Model loaded: " << config.model_path
            << " input=" << input_width_ << "x" << input_height_
            << " outputs=" << num_outputs << std::endl;

  // Warm up
  warmup();
}

// ============================================================
// Warmup — run one dummy inference
// ============================================================
void YoloV8Detector::warmup() {
  cv::Mat dummy(input_height_, input_width_, CV_8UC3, cv::Scalar(128, 128, 128));
  float sx, sy;
  auto blob = preprocess(dummy, sx, sy);

  // Create input tensor
  std::vector<int64_t> shape = {1, 3, input_height_, input_width_};
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      memory_info, reinterpret_cast<float*>(blob.data),
      blob.total() * blob.elemSize(), shape.data(), shape.size());

  std::vector<const char*> input_name_ptrs = {input_names_[0].c_str()};
  std::vector<const char*> output_name_ptrs;
  for (auto& n : output_names_) output_name_ptrs.push_back(n.c_str());

  auto output = session_->Run(Ort::RunOptions{nullptr},
                              input_name_ptrs.data(), &input_tensor, 1,
                              output_name_ptrs.data(), output_name_ptrs.size());

  std::cout << "[YOLOv8] Warmup done. Output shapes: ";
  for (auto& o : output) {
    auto info = o.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    std::cout << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i > 0) std::cout << "x";
      std::cout << shape[i];
    }
    std::cout << "] ";
  }
  std::cout << std::endl;
}

// ============================================================
// Preprocess: resize → normalize → CHW blob
// ============================================================
cv::Mat YoloV8Detector::preprocess(const cv::Mat& frame,
                                    float& scale_x, float& scale_y) {
  int orig_h = frame.rows;
  int orig_w = frame.cols;

  cv::Mat resized;
  if (config_.detect_width > 0 && config_.detect_height > 0) {
    cv::resize(frame, resized,
               cv::Size(config_.detect_width, config_.detect_height),
               0, 0, cv::INTER_LINEAR);
    scale_x = static_cast<float>(orig_w) / config_.detect_width;
    scale_y = static_cast<float>(orig_h) / config_.detect_height;
  } else {
    // Resize to model input size
    cv::resize(frame, resized,
               cv::Size(input_width_, input_height_));
    scale_x = static_cast<float>(orig_w) / input_width_;
    scale_y = static_cast<float>(orig_h) / input_height_;
  }

  // BGR → RGB
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

  // Normalize to [0, 1]
  cv::Mat float_img;
  rgb.convertTo(float_img, CV_32F, 1.0 / 255.0);

  // HWC → CHW (3xHxW)
  std::vector<cv::Mat> channels(3);
  cv::split(float_img, channels);

  // Concatenate into a single continuous blob
  cv::Mat blob;
  cv::vconcat(channels, blob);  // 3H x W

  return blob;
}

// ============================================================
// Detect
// ============================================================
std::vector<PersonDetection> YoloV8Detector::detect(
    const cv::Mat& frame, int frame_index) {

  if (frame.empty()) return {};

  float scale_x = 1.0f, scale_y = 1.0f;
  auto blob = preprocess(frame, scale_x, scale_y);

  // Determine actual inference size
  int infer_w = (config_.detect_width > 0) ? config_.detect_width : input_width_;
  int infer_h = (config_.detect_height > 0) ? config_.detect_height : input_height_;

  // Create input tensor
  std::vector<int64_t> shape = {1, 3, infer_h, infer_w};
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  size_t blob_size = static_cast<size_t>(3) * infer_h * infer_w;
  std::vector<float> blob_data(blob_size);
  std::memcpy(blob_data.data(), blob.data, blob_size * sizeof(float));

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      memory_info, blob_data.data(), blob_data.size(),
      shape.data(), shape.size());

  // Run inference
  std::vector<const char*> input_name_ptrs = {input_names_[0].c_str()};
  std::vector<const char*> output_name_ptrs;
  for (auto& n : output_names_) output_name_ptrs.push_back(n.c_str());

  auto output_tensors = session_->Run(
      Ort::RunOptions{nullptr},
      input_name_ptrs.data(), &input_tensor, 1,
      output_name_ptrs.data(), output_name_ptrs.size());

  return postprocess(output_tensors, scale_x, scale_y, frame_index);
}

// ============================================================
// Postprocess: parse YOLOv8 output + NMS
// ============================================================
std::vector<PersonDetection> YoloV8Detector::postprocess(
    const std::vector<Ort::Value>& output_tensors,
    float scale_x, float scale_y, int frame_index) {

  std::vector<PersonDetection> detections;

  if (output_tensors.empty()) return detections;

  auto& output = output_tensors[0];
  auto info = output.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();

  // YOLOv8 output shape: [1, 84, N] (84 = 4 bbox + 80 classes)
  // or [1, N, 84] depending on export
  const float* data = output.GetTensorData<float>();

  int num_boxes = 0;
  int num_attrs = 0;

  if (shape.size() == 3) {
    if (shape[1] < shape[2]) {
      // [1, 84, N] — channels first
      num_attrs = static_cast<int>(shape[1]);
      num_boxes = static_cast<int>(shape[2]);
    } else {
      // [1, N, 84] — channels last
      num_boxes = static_cast<int>(shape[1]);
      num_attrs = static_cast<int>(shape[2]);
    }
  } else {
    return detections;
  }

  // For YOLOv8: first 4 values are cx, cy, w, h; rest are class scores
  int class_offset = 4;  // bbox attributes come first
  int num_classes = num_attrs - class_offset;

  bool channels_first = (shape[1] < shape[2]);

  auto get_val = [&](int box_idx, int attr_idx) -> float {
    if (channels_first) {
      return data[attr_idx * num_boxes + box_idx];
    } else {
      return data[box_idx * num_attrs + attr_idx];
    }
  };

  struct RawDetection {
    float x1, y1, x2, y2;
    float score;
  };

  std::vector<RawDetection> raw_dets;

  for (int i = 0; i < num_boxes; ++i) {
    // Get class scores
    float max_score = 0.0f;
    int max_class = -1;
    for (int c = 0; c < num_classes; ++c) {
      float score = get_val(i, class_offset + c);
      if (score > max_score) {
        max_score = score;
        max_class = c;
      }
    }

    // Filter by confidence and class
    if (max_score < config_.confidence) continue;
    if (config_.class_id >= 0 && max_class != config_.class_id) continue;

    // Parse bbox (cx, cy, w, h)
    float cx = get_val(i, 0);
    float cy = get_val(i, 1);
    float w  = get_val(i, 2);
    float h  = get_val(i, 3);

    float x1 = (cx - w / 2.0f) * scale_x;
    float y1 = (cy - h / 2.0f) * scale_y;
    float x2 = (cx + w / 2.0f) * scale_x;
    float y2 = (cy + h / 2.0f) * scale_y;

    raw_dets.push_back({x1, y1, x2, y2, max_score});
  }

  // Apply NMS
  if (raw_dets.empty()) return detections;

  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  for (auto& d : raw_dets) {
    boxes.emplace_back(
        static_cast<int>(d.x1), static_cast<int>(d.y1),
        static_cast<int>(d.x2 - d.x1), static_cast<int>(d.y2 - d.y1));
    scores.push_back(d.score);
  }

  std::vector<int> nms_indices;
  cv::dnn::NMSBoxes(boxes, scores, config_.confidence, config_.nms_iou, nms_indices);

  auto now = std::chrono::steady_clock::now();
  double timestamp = std::chrono::duration<double>(now.time_since_epoch()).count();

  for (int idx : nms_indices) {
    auto& d = raw_dets[idx];
    BoundingBox bbox{d.x1, d.y1, d.x2, d.y2, d.score};

    // Filter tiny boxes
    if (bbox.width() < 20 || bbox.height() < 20) continue;

    detections.push_back({frame_index, timestamp, bbox, std::nullopt});
  }

  // Sort by confidence descending
  std::sort(detections.begin(), detections.end(),
            [](const auto& a, const auto& b) {
              return a.bbox.confidence > b.bbox.confidence;
            });

  return detections;
}

}  // namespace water_behavior
