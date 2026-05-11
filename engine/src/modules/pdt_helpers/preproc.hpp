#ifndef __PDT_PREPROC_HELPERS__
#define __PDT_PREPROC_HELPERS__

#include "pet_detector.h"
#include "core/framework/bounding_box.hpp"
#include "core/framework/rectangle.hpp"
#include "opencv2/opencv.hpp"
#include <vector>

namespace vizpet { namespace pdt_helpers {

cv::Mat preprocess_for_detector(char* image_buffer,
                                int width, int height,
                                int target_width, int target_height,
                                int image_rotation,
                                vizpet::PetDetector::ImageFormat image_format);

vizpet::Rectangle rotation_corrected_roi(vizpet::Rectangle roi,
                                         int width, int height,
                                         int angular_clockwise_rotation);

void correct_roi_boxes(std::vector<vizpet::BoundingBox>& boxes,
                       int target_width, int target_height,
                       int angular_rotation_clockwise,
                       int width, int height);

}} // namespace vizpet::pdt_helpers

#endif // __PDT_PREPROC_HELPERS__
