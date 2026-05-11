#ifndef __PDT_DETECTOR_HELPERS__
#define __PDT_DETECTOR_HELPERS__

#include "core/framework/bounding_box.hpp"
#include "tagger/base_tagger.hpp"
#include "opencv2/opencv.hpp"
#include <vector>

namespace vizpet { namespace pdt_helpers {

// Comparators -------------------------------------------------------------
bool confidence_comparator(const vizpet::BoundingBox& a, const vizpet::BoundingBox& b);
bool score_comparator(const vizpet::BoundingBox& a, const vizpet::BoundingBox& b);

// Box utilities -----------------------------------------------------------
vizpet::BoundingBox find_max_score_box(std::vector<vizpet::BoundingBox>& boxes);
bool box_in_list(const vizpet::BoundingBox& box,
                 const std::vector<vizpet::BoundingBox>& boxes);

// Detector pipeline -------------------------------------------------------
// Runs `tagger->get_boxes(image)` plus all bounding-box hooks. Reports
// the milliseconds spent in get_boxes via out_detector_ms.
std::vector<vizpet::BoundingBox> run_detector(BaseTagger& tagger,
                                              const cv::Mat& image,
                                              long long& out_detector_ms);

// Pet/face/eye association logic. Mutates `result_boxes` in-place to the
// associated set (pets first, then associated petfaces/eyes, then others).
// Tag IDs are configurable for reuse from other contexts.
void associate_pet_face_eyes(std::vector<vizpet::BoundingBox>& result_boxes,
                             int pet_id = 5,
                             int petface_id = 3,
                             int peteyes_id = 6);

}} // namespace vizpet::pdt_helpers

#endif // __PDT_DETECTOR_HELPERS__
