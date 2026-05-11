#ifndef __PDT_DUMP_UTILS__
#define __PDT_DUMP_UTILS__

// Image dump helpers used by PDT for debug/visualization. These functions
// are always compiled (they do not require DUMPBOX/DUMPBOX1 to be defined),
// but the call sites in PDTImpl gate them behind those macros so release
// builds don't actually invoke them.

#include "core/framework/bounding_box.hpp"
#include "opencv2/opencv.hpp"
#include <set>
#include <vector>

namespace vizpet { namespace pdt_helpers {

// Write `image` to `path_format` (single %d) at `counter`, chmod 0777.
void dump_raw_image(const cv::Mat& image,
                    const char* path_format,
                    int counter);

// Convert NV21 buffer to BGR (without rotation) and dump to disk.
// Only available when ANDROID_ARM_NEON is defined (the underlying
// vizpet_arm_neon::nv21_resize_convert_without_rotate is built then).
#ifdef ANDROID_ARM_NEON
void dump_nv21_buffer(char* image_buffer, int width, int height,
                      int rotation,
                      const char* path_format, int counter);
#endif

// Draw `boxes` (filtered by `only_tag_ids` if non-empty) onto a copy of
// `image` and write to `path_format` (single %d). Label is "tagid_score"
// by default; pass include_trackid=true for "trackid_tagid_score".
void dump_boxes_on_image(cv::Mat image,
                         const std::vector<vizpet::BoundingBox>& boxes,
                         const char* path_format,
                         int counter,
                         const cv::Scalar& color = cv::Scalar(0, 0, 255),
                         int thickness = 3,
                         const std::set<int>& only_tag_ids = {},
                         bool include_trackid = false);

}} // namespace vizpet::pdt_helpers

#endif // __PDT_DUMP_UTILS__
