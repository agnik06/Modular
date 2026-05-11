#include "detector_helpers.hpp"
#include "modules/detector/filterer/roi_utils.hpp"
#include "logger/timer.hpp"
#include <algorithm>

namespace vizpet { namespace pdt_helpers {

bool confidence_comparator(const vizpet::BoundingBox& a, const vizpet::BoundingBox& b) {
    return b.score < a.score;
}

bool score_comparator(const vizpet::BoundingBox& a, const vizpet::BoundingBox& b) {
    return a.score > b.score;
}

vizpet::BoundingBox find_max_score_box(std::vector<vizpet::BoundingBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), score_comparator);
    return boxes[0];
}

bool box_in_list(const vizpet::BoundingBox& box,
                 const std::vector<vizpet::BoundingBox>& boxes) {
    for (const auto& other : boxes) {
        if (box.location.left   == other.location.left  &&
            box.location.top    == other.location.top   &&
            box.location.right  == other.location.right &&
            box.location.bottom == other.location.bottom) {
            return true;
        }
    }
    return false;
}

std::vector<vizpet::BoundingBox> run_detector(BaseTagger& tagger,
                                              const cv::Mat& image,
                                              long long& out_detector_ms) {
    auto start = CURRENT_TIME;
    std::vector<vizpet::BoundingBox> boxes = tagger.get_boxes(image);
    auto end = CURRENT_TIME;
    out_detector_ms = end - start;
    for (auto& hook : tagger.bounding_box_hooks) {
        boxes = hook(boxes, {});
    }
    return boxes;
}

void associate_pet_face_eyes(std::vector<vizpet::BoundingBox>& result_boxes,
                             int pet_id, int petface_id, int peteyes_id) {
    std::vector<vizpet::BoundingBox> pet_boxes;
    std::vector<vizpet::BoundingBox> pet_face_boxes;
    std::vector<vizpet::BoundingBox> pet_eyes_boxes;
    std::vector<vizpet::BoundingBox> other_boxes;
    std::vector<vizpet::BoundingBox> overlapping_petface_boxes;
    std::vector<vizpet::BoundingBox> total_overlapping_petface_boxes;
    std::vector<vizpet::BoundingBox> total_overlapping_pet_eye_boxes;
    std::vector<vizpet::BoundingBox> overlapping_pet_eye_boxes;
    std::vector<vizpet::BoundingBox> pet_face_final_boxes;
    std::vector<vizpet::BoundingBox> pet_eye_final_boxes;

    for (size_t i = 0; i < result_boxes.size(); i++) {
        if      (result_boxes[i].tag_id == pet_id)     pet_boxes.push_back(result_boxes[i]);
        else if (result_boxes[i].tag_id == petface_id) pet_face_boxes.push_back(result_boxes[i]);
        else if (result_boxes[i].tag_id == peteyes_id) pet_eyes_boxes.push_back(result_boxes[i]);
        else                                            other_boxes.push_back(result_boxes[i]);
    }

    // Associate pet faces with pet bodies.
    for (vizpet::BoundingBox& pet_box : pet_boxes) {
        overlapping_petface_boxes.clear();
        for (size_t i = 0; i < pet_face_boxes.size(); i++) {
            int overlap = ROIUtils::check_overlap_box(pet_box.location, pet_face_boxes[i].location, 0.85);
            if (overlap != -1) {
                overlapping_petface_boxes.push_back(pet_face_boxes[i]);
                total_overlapping_petface_boxes.push_back(pet_face_boxes[i]);
            }
        }
        if (overlapping_petface_boxes.size() == 1) {
            if (pet_face_final_boxes.empty() ||
                !box_in_list(overlapping_petface_boxes[0], pet_face_final_boxes)) {
                pet_face_final_boxes.push_back(overlapping_petface_boxes[0]);
            }
        } else if (overlapping_petface_boxes.size() > 1) {
            vizpet::BoundingBox merged_box = find_max_score_box(overlapping_petface_boxes);
            if (pet_face_final_boxes.empty() ||
                !box_in_list(merged_box, pet_face_final_boxes)) {
                pet_face_final_boxes.push_back(merged_box);
            }
        }
    }

    // Carry over orphan pet faces (no associated pet body).
    for (size_t i = 0; i < pet_face_boxes.size(); i++) {
        if (!box_in_list(pet_face_boxes[i], total_overlapping_petface_boxes)) {
            pet_face_final_boxes.push_back(pet_face_boxes[i]);
        }
    }

    // Propagate trackid from pet -> pet face.
    for (size_t i = 0; i < pet_boxes.size(); i++) {
        if (pet_boxes[i].trackid == -1) continue;
        for (size_t j = 0; j < pet_face_final_boxes.size(); j++) {
            int overlap = ROIUtils::check_overlap_box(pet_boxes[i].location,
                                                     pet_face_final_boxes[j].location, 0.85);
            if (overlap != -1) {
                pet_face_final_boxes[j].trackid = pet_boxes[i].trackid;
                break;
            }
        }
    }

    // Associate pet eyes with pet faces.
    for (vizpet::BoundingBox& pet_face_box : pet_face_boxes) {
        overlapping_pet_eye_boxes.clear();
        for (size_t i = 0; i < pet_eyes_boxes.size(); i++) {
            int overlap = ROIUtils::check_overlap_box(pet_face_box.location,
                                                     pet_eyes_boxes[i].location, 0.85);
            if (overlap != -1) {
                overlapping_pet_eye_boxes.push_back(pet_eyes_boxes[i]);
                total_overlapping_pet_eye_boxes.push_back(pet_eyes_boxes[i]);
            }
        }
        if (overlapping_pet_eye_boxes.size() == 1) {
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
        } else if (overlapping_pet_eye_boxes.size() == 2) {
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[1]);
        } else if (overlapping_pet_eye_boxes.size() > 2) {
            std::sort(overlapping_pet_eye_boxes.begin(), overlapping_pet_eye_boxes.end(),
                      score_comparator);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[1]);
        }
    }

    // Propagate trackid from pet face -> pet eye.
    for (size_t i = 0; i < pet_face_final_boxes.size(); i++) {
        if (pet_face_final_boxes[i].trackid == -1) continue;
        for (size_t j = 0; j < pet_eye_final_boxes.size(); j++) {
            int overlap = ROIUtils::check_overlap_box(pet_face_final_boxes[i].location,
                                                     pet_eye_final_boxes[j].location, 0.85);
            if (overlap != -1) {
                pet_eye_final_boxes[j].trackid = pet_face_final_boxes[i].trackid;
            }
        }
    }

    result_boxes.clear();
    for (const auto& b : pet_boxes)            result_boxes.push_back(b);
    for (const auto& b : pet_face_final_boxes) result_boxes.push_back(b);
    for (const auto& b : pet_eye_final_boxes)  result_boxes.push_back(b);
    for (const auto& b : other_boxes)          result_boxes.push_back(b);
}

}} // namespace vizpet::pdt_helpers
