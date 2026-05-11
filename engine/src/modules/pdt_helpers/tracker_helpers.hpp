#ifndef __PDT_TRACKER_HELPERS__
#define __PDT_TRACKER_HELPERS__

#include "pet_detector.h"
#include "core/framework/bounding_box.hpp"
#include "modules/detector/tracker_wrapper/tracker/OCSort.hpp"
#include <Eigen/Core>
#include <initializer_list>
#include <vector>

namespace vizpet { namespace pdt_helpers {

// Default OCSort parameters used by PDT (kept here so any caller wanting
// the same configuration gets it for free).
struct OCSortConfig {
    float det_thresh   = 0.3f;
    int   track_buffer = 30;
    int   min_hits     = 1;
    float iou_thresh   = 0.5f;
    int   delta_t      = 3;
    const char* assoc  = "iou";
    float inertia      = 0.2f;
    bool  use_byte     = false;
};

ocsort::OCSort* make_ocsort_tracker(const OCSortConfig& cfg = OCSortConfig{});

// Run an OCSort update with no detections (used to age the tracker
// when the current frame has none of interest).
void update_tracker_empty(ocsort::OCSort& tracker,
                          const Eigen::Vector2f& img_info,
                          const Eigen::Vector2f& img_size,
                          long long& out_tracker_ms);

// Build the (N x 5) detection matrix expected by OCSort from a subset of
// boxes (selected via `indices` into `boxes`).
Eigen::MatrixXf build_dets_matrix(const std::vector<vizpet::BoundingBox>& boxes,
                                  const std::vector<int>& indices);

// Same but for the full vector (every box becomes a detection row).
Eigen::MatrixXf build_dets_matrix(const std::vector<vizpet::BoundingBox>& boxes);

// Indices of boxes whose tag_id is in `tag_ids`.
std::vector<int> filter_indices_by_tag(const std::vector<vizpet::BoundingBox>& boxes,
                                       std::initializer_list<int> tag_ids);

// Find the index in `boxes` (optionally restricted to `indices`/`matched`)
// closest to a track box [tx1, ty1, tx2, ty2]. Returns -1 if no candidate.
int find_best_detection_for_track(float tx1, float ty1, float tx2, float ty2,
                                  const std::vector<vizpet::BoundingBox>& boxes);

int find_best_detection_for_track(float tx1, float ty1, float tx2, float ty2,
                                  const std::vector<vizpet::BoundingBox>& boxes,
                                  const std::vector<int>& indices,
                                  const std::vector<bool>& matched);

// Map tagger class id to the public TagCategory enum.
vizpet::PetDetector::TagCategory class_id_to_tag_category(int class_id);

}} // namespace vizpet::pdt_helpers

#endif // __PDT_TRACKER_HELPERS__
