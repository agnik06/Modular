#include "tracker_helpers.hpp"
#include "logger/timer.hpp"
#include <limits>

namespace vizpet { namespace pdt_helpers {

ocsort::OCSort* make_ocsort_tracker(const OCSortConfig& cfg) {
    return new ocsort::OCSort(cfg.det_thresh,
                              cfg.track_buffer,
                              cfg.min_hits,
                              cfg.iou_thresh,
                              cfg.delta_t,
                              cfg.assoc,
                              cfg.inertia,
                              cfg.use_byte);
}

void update_tracker_empty(ocsort::OCSort& tracker,
                          const Eigen::Vector2f& img_info,
                          const Eigen::Vector2f& img_size,
                          long long& out_tracker_ms) {
    Eigen::MatrixXf empty_dets(0, 5);
    auto start = CURRENT_TIME;
    tracker.update(empty_dets, img_info, img_size);
    auto end = CURRENT_TIME;
    out_tracker_ms = end - start;
}

Eigen::MatrixXf build_dets_matrix(const std::vector<vizpet::BoundingBox>& boxes,
                                  const std::vector<int>& indices) {
    Eigen::MatrixXf dets(indices.size(), 5);
    for (size_t i = 0; i < indices.size(); i++) {
        int idx = indices[i];
        dets(i, 0) = boxes[idx].location.left;
        dets(i, 1) = boxes[idx].location.top;
        dets(i, 2) = boxes[idx].location.right;
        dets(i, 3) = boxes[idx].location.bottom;
        dets(i, 4) = boxes[idx].score;
    }
    return dets;
}

Eigen::MatrixXf build_dets_matrix(const std::vector<vizpet::BoundingBox>& boxes) {
    Eigen::MatrixXf dets(boxes.size(), 5);
    for (size_t i = 0; i < boxes.size(); i++) {
        dets(i, 0) = boxes[i].location.left;
        dets(i, 1) = boxes[i].location.top;
        dets(i, 2) = boxes[i].location.right;
        dets(i, 3) = boxes[i].location.bottom;
        dets(i, 4) = boxes[i].score;
    }
    return dets;
}

std::vector<int> filter_indices_by_tag(const std::vector<vizpet::BoundingBox>& boxes,
                                       std::initializer_list<int> tag_ids) {
    std::vector<int> out;
    out.reserve(boxes.size());
    for (size_t i = 0; i < boxes.size(); i++) {
        for (int t : tag_ids) {
            if (boxes[i].tag_id == t) { out.push_back((int)i); break; }
        }
    }
    return out;
}

int find_best_detection_for_track(float tx1, float ty1, float tx2, float ty2,
                                  const std::vector<vizpet::BoundingBox>& boxes) {
    if (boxes.empty()) return -1;
    float best_dist = std::numeric_limits<float>::max();
    int best_idx = 0;
    for (size_t j = 0; j < boxes.size(); j++) {
        float dx1 = tx1 - boxes[j].location.left;
        float dy1 = ty1 - boxes[j].location.top;
        float dx2 = tx2 - boxes[j].location.right;
        float dy2 = ty2 - boxes[j].location.bottom;
        float dist = dx1*dx1 + dy1*dy1 + dx2*dx2 + dy2*dy2;
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = (int)j;
        }
    }
    return best_idx;
}

int find_best_detection_for_track(float tx1, float ty1, float tx2, float ty2,
                                  const std::vector<vizpet::BoundingBox>& boxes,
                                  const std::vector<int>& indices,
                                  const std::vector<bool>& matched) {
    float best_dist = std::numeric_limits<float>::max();
    int best_idx = -1;
    for (size_t j = 0; j < indices.size(); j++) {
        if (matched[j]) continue;
        int box_idx = indices[j];
        float dx1 = tx1 - boxes[box_idx].location.left;
        float dy1 = ty1 - boxes[box_idx].location.top;
        float dx2 = tx2 - boxes[box_idx].location.right;
        float dy2 = ty2 - boxes[box_idx].location.bottom;
        float dist = dx1*dx1 + dy1*dy1 + dx2*dx2 + dy2*dy2;
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = (int)j;
        }
    }
    return best_idx;
}

vizpet::PetDetector::TagCategory class_id_to_tag_category(int class_id) {
    switch (class_id) {
        case 1: return vizpet::PetDetector::TagCategory::TAG_OBJECT;
        case 2: return vizpet::PetDetector::TagCategory::TAG_PERSON;
        case 3: return vizpet::PetDetector::TagCategory::TAG_PETFACE;
        case 5: return vizpet::PetDetector::TagCategory::TAG_PET;
        case 6: return vizpet::PetDetector::TagCategory::TAG_PET_EYES;
        default: return vizpet::PetDetector::TagCategory::TAG_INVALID;
    }
}

}} // namespace vizpet::pdt_helpers
