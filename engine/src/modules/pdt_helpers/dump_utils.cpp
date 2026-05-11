#include "dump_utils.hpp"
#include "logger/logger.hpp"
#ifdef ANDROID_ARM_NEON
#include "utils/image_utils_neon.hpp"
#endif
#include <sys/stat.h>
#include <cstdio>
#include <string>

namespace vizpet { namespace pdt_helpers {

namespace {
inline void chmod_777(const char* path) {
    if (-1 == chmod(path, 0777)) {
        LG << "no chmod";
    }
}
} // namespace

void dump_raw_image(const cv::Mat& image,
                    const char* path_format,
                    int counter) {
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), path_format, counter);
    cv::imwrite(buffer, image);
    chmod_777(buffer);
}

#ifdef ANDROID_ARM_NEON
void dump_nv21_buffer(char* image_buffer, int width, int height,
                      int rotation,
                      const char* path_format, int counter) {
    cv::Mat image = vizpet_arm_neon::nv21_resize_convert_without_rotate(
        image_buffer, width, height, width, height, rotation);
    dump_raw_image(image, path_format, counter);
}
#endif

void dump_boxes_on_image(cv::Mat image,
                         const std::vector<vizpet::BoundingBox>& boxes,
                         const char* path_format,
                         int counter,
                         const cv::Scalar& color,
                         int thickness,
                         const std::set<int>& only_tag_ids,
                         bool include_trackid) {
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), path_format, counter);
    LG << "dump detector boxes";

    for (size_t i = 0; i < boxes.size(); i++) {
        if (!only_tag_ids.empty() && only_tag_ids.find(boxes[i].tag_id) == only_tag_ids.end()) {
            continue;
        }
        cv::rectangle(image,
                      cv::Point(boxes[i].location.left,  boxes[i].location.top),
                      cv::Point(boxes[i].location.right, boxes[i].location.bottom),
                      color, thickness);
        std::string label;
        if (include_trackid) {
            label = std::to_string(boxes[i].trackid) + "_" +
                    std::to_string(boxes[i].tag_id)  + "_" +
                    std::to_string(boxes[i].score);
        } else {
            label = std::to_string(boxes[i].tag_id) + "_" +
                    std::to_string(boxes[i].score);
        }
        cv::putText(image, label,
                    cv::Point(boxes[i].location.left, boxes[i].location.top),
                    cv::FONT_HERSHEY_SIMPLEX, 1, color, thickness);
    }
    cv::imwrite(buffer, image);
    chmod_777(buffer);
}

}} // namespace vizpet::pdt_helpers
