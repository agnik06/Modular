#include "preproc.hpp"
#include "utils/image_utils.hpp"
#include "utils/image_utils_neon.hpp"

namespace vizpet { namespace pdt_helpers {

cv::Mat preprocess_for_detector(char* image_buffer,
                                int width, int height,
                                int target_width, int target_height,
                                int image_rotation,
                                vizpet::PetDetector::ImageFormat image_format) {
    cv::Mat image;
    if (image_format == vizpet::PetDetector::ImageFormat::NV12) {
        image = nv_convert_resize_rotate(image_buffer, width, height,
                                         target_width, target_height,
                                         image_rotation, image_format);
    } else if (image_format == vizpet::PetDetector::ImageFormat::NV21) {
#ifdef ANDROID_ARM_NEON
        image = vizpet_arm_neon::nv21_resize_convert_rotate(image_buffer, width, height,
                                                            target_width, target_height,
                                                            image_rotation);
#else
        image = nv_convert_resize_rotate(image_buffer, width, height,
                                         target_width, target_height,
                                         image_rotation, image_format);
#endif
    } else {
        image = get_bgr_mat_from_buffer(image_buffer, width, height,
                                        image_format, target_width, target_height);
        image = rotate_image(image, image_rotation);
    }
    return image;
}

vizpet::Rectangle rotation_corrected_roi(vizpet::Rectangle roi,
                                         int width, int height,
                                         int angular_clockwise_rotation) {
    vizpet::Rectangle bounds({roi.left, roi.top, roi.right, roi.bottom});
    int image_width  = width;
    int image_height = height;
    switch (angular_clockwise_rotation) {
        case 270:
            bounds = {bounds.top, image_height - bounds.right,
                      bounds.bottom, image_height - bounds.left};
            break;
        case 180:
            bounds = {image_width - bounds.right, image_height - bounds.bottom,
                      image_width - bounds.left,  image_height - bounds.top};
            break;
        case 90:
            bounds = {image_width - bounds.bottom, bounds.left,
                      image_width - bounds.top,    bounds.right};
            break;
    }
    return bounds;
}

void correct_roi_boxes(std::vector<vizpet::BoundingBox>& boxes,
                       int target_width, int target_height,
                       int angular_rotation_clockwise,
                       int width, int height) {
    for (size_t i = 0; i < boxes.size(); i++) {
        vizpet::Rectangle region = rotation_corrected_roi(
            vizpet::Rectangle(boxes[i].location.left,
                              boxes[i].location.top,
                              boxes[i].location.right,
                              boxes[i].location.bottom),
            target_width, target_height, angular_rotation_clockwise);

        boxes[i].location.left   = (int)(((float)region.left)   * (((float)width)  / ((float)target_width)));
        boxes[i].location.top    = (int)(((float)region.top)    * (((float)height) / ((float)target_height)));
        boxes[i].location.right  = (int)(((float)region.right)  * (((float)width)  / ((float)target_width)));
        boxes[i].location.bottom = (int)(((float)region.bottom) * (((float)height) / ((float)target_height)));
    }
}

}} // namespace vizpet::pdt_helpers
