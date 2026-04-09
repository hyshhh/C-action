#pragma once

#include <string>
#include <vector>
#include <optional>
#include <chrono>
#include <map>

namespace water_behavior {

// ============================================================
// 行为严重等级
// ============================================================
enum class Severity {
  kNormal,
  kWarning,
  kCritical,
  kUnknown
};

// ============================================================
// 预定义行为 ID
// ============================================================
enum class BehaviorID {
  kDrowning,      // "0"
  kSwimming,      // "1"
  kClimbing,      // "2"
  kNormalWalking, // "3"
  kWaterHelping,  // "4"
  kAboard,        // "5"
  kUnknown
};

inline std::string BehaviorIDToString(BehaviorID id) {
  switch (id) {
    case BehaviorID::kDrowning:      return "0";
    case BehaviorID::kSwimming:      return "1";
    case BehaviorID::kClimbing:      return "2";
    case BehaviorID::kNormalWalking: return "3";
    case BehaviorID::kWaterHelping:  return "4";
    case BehaviorID::kAboard:        return "5";
    default:                         return "unknown";
  }
}

inline std::string SeverityToString(Severity s) {
  switch (s) {
    case Severity::kCritical: return "critical";
    case Severity::kWarning:  return "warning";
    case Severity::kNormal:   return "normal";
    default:                  return "unknown";
  }
}

inline Severity StringToSeverity(const std::string& s) {
  if (s == "critical") return Severity::kCritical;
  if (s == "warning")  return Severity::kWarning;
  if (s == "normal")   return Severity::kNormal;
  return Severity::kUnknown;
}

// ============================================================
// 检测框
// ============================================================
struct BoundingBox {
  float x1, y1, x2, y2;
  float confidence;

  float width()  const { return x2 - x1; }
  float height() const { return y2 - y1; }
  float area()   const { return width() * height(); }
  std::pair<float, float> center() const {
    return {x1 + width() / 2.0f, y1 + height() / 2.0f};
  }
};

// ============================================================
// 单帧人体检测结果
// ============================================================
struct PersonDetection {
  int frame_index;
  double timestamp;
  BoundingBox bbox;
  std::optional<int> track_id;  // ByteTrack 跟踪 ID
};

// ============================================================
// 行为识别结果
// ============================================================
struct BehaviorResult {
  std::string behavior_id;    // "0"-"5" or "unknown"
  std::string behavior_label; // 中文标签
  std::string description;
  Severity severity;
  float confidence = 0.0f;

  bool is_alert() const {
    return severity == Severity::kCritical || severity == Severity::kWarning;
  }
};

// ============================================================
// 单帧分析结果
// ============================================================
struct FrameAnalysis {
  int frame_index;
  double timestamp;
  int frame_width;
  int frame_height;
  std::vector<PersonDetection> detections;
  std::vector<BehaviorResult> behaviors;
  double processing_time = 0.0;
};

// ============================================================
// 分析报告
// ============================================================
struct AnalysisReport {
  std::string source;
  double start_time = 0.0;
  double end_time = 0.0;
  int total_frames = 0;
  int processed_frames = 0;
  int total_detections = 0;
  std::map<std::string, int> behavior_counts;
  std::vector<std::map<std::string, std::string>> alerts;
};

// ============================================================
// 行为类别定义 (对应 config.yaml 中的 behavior_classes)
// ============================================================
struct BehaviorClass {
  std::string id;
  std::string label_cn;
  std::string label_en;
  std::string severity;
  std::string description;
};

}  // namespace water_behavior
