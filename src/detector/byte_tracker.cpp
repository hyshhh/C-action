#include "water_behavior_recognition/detector/byte_tracker.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>

namespace water_behavior {

// ============================================================
// STrack static ID counter
// ============================================================
int STrack::next_id() {
  static int counter = 0;
  return ++counter;
}

// ============================================================
// STrack
// ============================================================
STrack::STrack(const BoundingBox& bbox, float score, int frame_id)
    : track_id_(next_id()),
      frame_id_(frame_id),
      start_frame_(frame_id),
      tracklet_len_(0),
      is_activated_(false),
      score_(score),
      state_(State::kNew),
      cx_((bbox.x1 + bbox.x2) / 2.0f),
      cy_((bbox.y1 + bbox.y2) / 2.0f),
      w_(bbox.x2 - bbox.x1),
      h_(bbox.y2 - bbox.y1),
      vx_(0), vy_(0) {}

void STrack::activate(int frame_id) {
  is_activated_ = true;
  frame_id_ = frame_id;
  state_ = State::kTracked;
  tracklet_len_ = 1;
}

void STrack::re_activate(const STrack& new_track, int frame_id, bool new_id) {
  // Simple state copy (no Kalman)
  cx_ = new_track.cx_;
  cy_ = new_track.cy_;
  w_ = new_track.w_;
  h_ = new_track.h_;
  score_ = new_track.score_;
  frame_id_ = frame_id;
  state_ = State::kTracked;
  tracklet_len_ = 0;
  if (new_id) {
    track_id_ = next_id();
  }
}

void STrack::update(const STrack& new_track, int frame_id) {
  frame_id_ = frame_id;
  tracklet_len_++;
  state_ = State::kTracked;

  // Update position with velocity
  vx_ = new_track.cx_ - cx_;
  vy_ = new_track.cy_ - cy_;
  cx_ = new_track.cx_;
  cy_ = new_track.cy_;
  w_ = new_track.w_;
  h_ = new_track.h_;
  score_ = new_track.score_;
}

void STrack::predict() {
  cx_ += vx_;
  cy_ += vy_;
}

BoundingBox STrack::bbox() const {
  return BoundingBox{
    cx_ - w_ / 2.0f, cy_ - h_ / 2.0f,
    cx_ + w_ / 2.0f, cy_ + h_ / 2.0f,
    score_
  };
}

// ============================================================
// ByteTracker
// ============================================================
ByteTracker::ByteTracker(const TrackerConfig& config) : config_(config) {}

void ByteTracker::reset() {
  tracked_tracks_.clear();
  lost_tracks_.clear();
  removed_tracks_.clear();
  frame_id_ = 0;
}

// ============================================================
// IoU between two bboxes
// ============================================================
static float compute_iou(const BoundingBox& a, const BoundingBox& b) {
  float inter_x1 = std::max(a.x1, b.x1);
  float inter_y1 = std::max(a.y1, b.y1);
  float inter_x2 = std::min(a.x2, b.x2);
  float inter_y2 = std::min(a.y2, b.y2);

  float inter_w = std::max(0.0f, inter_x2 - inter_x1);
  float inter_h = std::max(0.0f, inter_y2 - inter_y1);
  float inter_area = inter_w * inter_h;

  float union_area = a.area() + b.area() - inter_area;
  if (union_area <= 0) return 0.0f;

  return inter_area / union_area;
}

// ============================================================
// Greedy IoU matching (simplified Hungarian)
// ============================================================
std::vector<std::pair<int, int>> ByteTracker::iou_matching(
    const std::vector<STrack*>& tracks,
    const std::vector<STrack*>& detections,
    float thresh) {

  std::vector<std::pair<int, int>> matches;

  if (tracks.empty() || detections.empty()) return matches;

  // Build IoU cost matrix
  size_t n_tracks = tracks.size();
  size_t n_dets = detections.size();

  std::vector<std::vector<float>> iou_matrix(n_tracks, std::vector<float>(n_dets, 0));
  for (size_t i = 0; i < n_tracks; ++i) {
    // Predict next position
    tracks[i]->predict();
    BoundingBox t_bbox = tracks[i]->bbox();
    for (size_t j = 0; j < n_dets; ++j) {
      BoundingBox d_bbox = detections[j]->bbox();
      iou_matrix[i][j] = compute_iou(t_bbox, d_bbox);
    }
  }

  // Greedy matching (best IoU first)
  std::vector<bool> track_used(n_tracks, false);
  std::vector<bool> det_used(n_dets, false);

  // Collect all candidate pairs above threshold
  struct Candidate {
    float iou;
    size_t track_idx;
    size_t det_idx;
    bool operator>(const Candidate& o) const { return iou > o.iou; }
  };

  std::vector<Candidate> candidates;
  for (size_t i = 0; i < n_tracks; ++i) {
    for (size_t j = 0; j < n_dets; ++j) {
      if (iou_matrix[i][j] >= thresh) {
        candidates.push_back({iou_matrix[i][j], i, j});
      }
    }
  }

  std::sort(candidates.begin(), candidates.end(), std::greater<Candidate>());

  for (auto& c : candidates) {
    if (track_used[c.track_idx] || det_used[c.det_idx]) continue;
    matches.push_back({static_cast<int>(c.track_idx), static_cast<int>(c.det_idx)});
    track_used[c.track_idx] = true;
    det_used[c.det_idx] = true;
  }

  return matches;
}

// ============================================================
// Update — main entry point
// ============================================================
std::vector<PersonDetection> ByteTracker::update(
    const std::vector<PersonDetection>& detections,
    int frame_index,
    int frame_width, int frame_height) {

  frame_id_ = frame_index;

  // Split detections into high-score and low-score
  std::vector<STrack> high_dets, low_dets;
  for (auto& det : detections) {
    STrack track(det.bbox, det.bbox.confidence, frame_index);
    if (det.bbox.confidence >= config_.track_high_thresh) {
      high_dets.push_back(track);
    } else if (det.bbox.confidence >= config_.track_low_thresh) {
      low_dets.push_back(track);
    }
  }

  // Predict existing tracks
  for (auto& t : tracked_tracks_) t->predict();
  for (auto& t : lost_tracks_) t->predict();

  // --- First association: tracked tracks with high-score detections ---
  std::vector<STrack*> tracked_ptrs, high_det_ptrs;
  for (auto& t : tracked_tracks_) tracked_ptrs.push_back(t.get());
  for (auto& d : high_dets) high_det_ptrs.push_back(&d);

  auto matches1 = iou_matching(tracked_ptrs, high_det_ptrs, config_.match_thresh);

  std::vector<bool> track_matched(tracked_tracks_.size(), false);
  std::vector<bool> high_matched(high_dets.size(), false);

  for (auto& [ti, di] : matches1) {
    tracked_tracks_[ti]->update(high_dets[di], frame_index);
    track_matched[ti] = true;
    high_matched[di] = true;
  }

  // --- Second association: remaining tracked with low-score detections ---
  std::vector<STrack*> unmatched_tracks;
  for (size_t i = 0; i < tracked_tracks_.size(); ++i) {
    if (!track_matched[i]) unmatched_tracks.push_back(tracked_tracks_[i].get());
  }

  std::vector<STrack*> low_det_ptrs;
  for (auto& d : low_dets) low_det_ptrs.push_back(&d);

  auto matches2 = iou_matching(unmatched_tracks, low_det_ptrs, 0.5f);

  std::vector<bool> low_matched(low_dets.size(), false);
  std::vector<bool> unmatched_tracks_mask(unmatched_tracks.size(), false);

  for (auto& [ti, di] : matches2) {
    unmatched_tracks[ti]->update(low_dets[di], frame_index);
    track_matched[std::distance(tracked_tracks_.data(),
                                reinterpret_cast<std::shared_ptr<STrack>*>(unmatched_tracks[ti]) -
                                nullptr)] = true;
    low_matched[di] = true;
  }

  // Mark unmatched tracked tracks as lost
  std::vector<std::shared_ptr<STrack>> new_tracked;
  for (size_t i = 0; i < tracked_tracks_.size(); ++i) {
    if (track_matched[i]) {
      new_tracked.push_back(tracked_tracks_[i]);
    } else {
      tracked_tracks_[i]->state_ = STrack::State::kLost;
      lost_tracks_.push_back(tracked_tracks_[i]);
    }
  }

  // --- Third association: lost tracks with high-score detections ---
  std::vector<STrack*> remaining_high;
  for (size_t i = 0; i < high_dets.size(); ++i) {
    if (!high_matched[i]) remaining_high.push_back(&high_dets[i]);
  }

  std::vector<STrack*> lost_ptrs;
  for (auto& t : lost_tracks_) lost_ptrs.push_back(t.get());

  auto matches3 = iou_matching(lost_ptrs, remaining_high, 0.5f);

  std::vector<bool> lost_matched(lost_tracks_.size(), false);
  std::vector<bool> remaining_high_matched(remaining_high.size(), false);

  for (auto& [li, hi] : matches3) {
    lost_tracks_[li]->re_activate(*remaining_high[hi], frame_index);
    new_tracked.push_back(lost_tracks_[li]);
    lost_matched[li] = true;
    remaining_high_matched[hi] = true;
  }

  // Remove old lost tracks
  std::vector<std::shared_ptr<STrack>> new_lost;
  for (size_t i = 0; i < lost_tracks_.size(); ++i) {
    if (!lost_matched[i]) {
      if (frame_id_ - lost_tracks_[i]->frame_id_ > config_.track_buffer) {
        lost_tracks_[i]->state_ = STrack::State::kRemoved;
        removed_tracks_.push_back(lost_tracks_[i]);
      } else {
        new_lost.push_back(lost_tracks_[i]);
      }
    }
  }

  // --- Create new tracks from unmatched high-score detections ---
  for (size_t i = 0; i < remaining_high.size(); ++i) {
    if (!remaining_high_matched[i]) {
      auto new_track = std::make_shared<STrack>(
          remaining_high[i]->bbox(), remaining_high[i]->score(), frame_index);
      new_track->activate(frame_index);
      new_tracked.push_back(new_track);
    }
  }

  tracked_tracks_ = new_tracked;
  lost_tracks_ = new_lost;

  // Build output
  std::vector<PersonDetection> result;
  for (auto& t : tracked_tracks_) {
    if (!t->is_activated()) continue;
    BoundingBox bbox = t->bbox();
    double timestamp = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    PersonDetection det;
    det.frame_index = frame_index;
    det.timestamp = timestamp;
    det.bbox = bbox;
    det.track_id = t->track_id();
    result.push_back(det);
  }

  return result;
}

}  // namespace water_behavior
