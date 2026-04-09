#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <memory>
#include "water_behavior_recognition/types.h"

namespace water_behavior {

struct TrackerConfig {
  float track_high_thresh = 0.5f;
  float track_low_thresh = 0.1f;
  float match_thresh = 0.8f;
  int track_buffer = 30;
  bool fuse_score = true;
};

// ============================================================
// Single tracked object
// ============================================================
class STrack {
public:
  STrack(const BoundingBox& bbox, float score, int frame_id);
  ~STrack() = default;

  void activate(int frame_id);
  void re_activate(const STrack& new_track, int frame_id, bool new_id = false);
  void update(const STrack& new_track, int frame_id);

  // Predict next state (simple linear)
  void predict();

  // Get current bbox
  BoundingBox bbox() const;

  int track_id() const { return track_id_; }
  int frame_id() const { return frame_id_; }
  int tracklet_len() const { return tracklet_len_; }
  bool is_activated() const { return is_activated_; }
  State state() const { return state_; }
  float score() const { return score_; }

  enum class State { kNew, kTracked, kLost, kRemoved };

private:
  static int next_id();

  int track_id_;
  int frame_id_;
  int start_frame_;
  int tracklet_len_;
  bool is_activated_;
  float score_;
  State state_;

  // Kalman-like state (simplified: just store bbox center + velocity)
  float cx_, cy_, w_, h_;
  float vx_, vy_;

  static constexpr int kMaxDisappeared = 30;
};

// ============================================================
// ByteTrack tracker
// ============================================================
class ByteTracker {
public:
  explicit ByteTracker(const TrackerConfig& config = TrackerConfig{});
  ~ByteTracker() = default;

  // Update tracker with new detections
  // Returns activated tracks with assigned track_ids
  std::vector<PersonDetection> update(
      const std::vector<PersonDetection>& detections,
      int frame_index,
      int frame_width, int frame_height);

  void reset();

private:
  // Association using IoU
  std::vector<std::pair<int, int>> linear_assignment(
      const std::vector<STrack*>& tracks,
      const std::vector<STrack*>& detections);

  // Compute IoU matrix
  cv::Mat compute_iou_cost(
      const std::vector<STrack*>& tracks,
      const std::vector<STrack*>& detections);

  // Hungarian algorithm (simplified greedy matching)
  std::vector<std::pair<int, int>> iou_matching(
      const std::vector<STrack*>& tracks,
      const std::vector<STrack*>& detections,
      float thresh);

  TrackerConfig config_;

  // Tracked and lost track lists
  std::vector<std::shared_ptr<STrack>> tracked_tracks_;
  std::vector<std::shared_ptr<STrack>> lost_tracks_;
  std::vector<std::shared_ptr<STrack>> removed_tracks_;

  int frame_id_ = 0;
};

}  // namespace water_behavior
