#include "pdt_impl.hpp"
#include "modules/pdt_helpers/preproc.hpp"
#include "modules/pdt_helpers/detector_helpers.hpp"
#include "modules/pdt_helpers/tracker_helpers.hpp"
#include "modules/pdt_helpers/dump_utils.hpp"
#include "sys/stat.h"
#include <limits>
#include <set>
#include <algorithm>

namespace pdth = vizpet::pdt_helpers;

namespace {
constexpr float kExecuteTrackingDetThresh = 0.3f;
constexpr int   kExecuteTrackingTrackBuffer = 30;
constexpr int   kExecuteTrackingDeltaT = 3;
constexpr float kExecuteTrackingIouThresh = 0.5f;
constexpr float kExecuteTrackingInertia = 0.2f;

long long g_exec_with_tracking_total_ms = 0;
long long g_start_keep_tracking_total_ms = 0;

long long g_detector_ewt_total_ms = 0;
long long g_detector_execute_total_ms = 0;
long long g_detector_execute_frame = 0;

pdth::OCSortConfig make_default_ocsort_cfg(int min_hits) {
    pdth::OCSortConfig cfg;
    cfg.det_thresh   = kExecuteTrackingDetThresh;
    cfg.track_buffer = kExecuteTrackingTrackBuffer;
    cfg.min_hits     = min_hits;
    cfg.iou_thresh   = kExecuteTrackingIouThresh;
    cfg.delta_t      = kExecuteTrackingDeltaT;
    cfg.assoc        = "iou";
    cfg.inertia      = kExecuteTrackingInertia;
    cfg.use_byte     = false;
    return cfg;
}
} // namespace


#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)
#define PET_OD_BUILD_INFO __PET_OD_VERSION__


PDTImpl::PDTImpl(){
    LG<<"VZ Debug: Using Pet ObjectDetector Built on : "<< std::string(__DATE__) << " " << std::string(__TIME__) << " IST";
    execute_ocsort_tracker = nullptr;
    #ifdef TEMPAVG
      execute_ocsort_tracker = nullptr;
      m_frame_number = 0;
    #endif
}
PDTImpl::~PDTImpl(){
    std::lock_guard<std::mutex> guard_initialize(this->initialize_mtx);
    std::lock_guard<std::mutex> guard_execute(this->execute_mtx);
    std::lock_guard<std::mutex> guard_track_execute(this->execute_tracking_mtx);
    std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);
    tagger = nullptr;
     #ifdef DUMPBOX
      LOGV("VZ Debug: ~PDTImpl execute_with_track = [%d]", execute_with_track);
    #endif
     #ifdef TEMPAVG
      reset_execute_ocsort_tracker();
    #endif

    LG<<"Deleting Pet ObjectDetector...............";
}
#ifdef TEMPAVG
void PDTImpl::reset_execute_ocsort_tracker(){
    if(execute_ocsort_tracker){
      delete execute_ocsort_tracker;
      execute_ocsort_tracker = nullptr;
    }
    ocsort::KalmanBoxTracker::count = 0;
    m_frame_number = 0;
    movingAvgVec.clear();
    movingAvgVec.shrink_to_fit();
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_exec_with_tracking_total_ms;
    g_exec_with_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_detector_ewt_total_ms;
    g_detector_ewt_total_ms = 0;
}
#endif


#ifdef TEMPAVG
void PDTImpl::cleanup_moving_averages() {
    int current_frame = m_frame_number;
    movingAvgVec.erase(
        std::remove_if(movingAvgVec.begin(), movingAvgVec.end(),
            [current_frame](const movingAvg& avg) {
                return (current_frame - avg.last_updated_frame) > 50;
            }),
        movingAvgVec.end()
    );

    if (movingAvgVec.size() > MAX_MOVING_AVG_SIZE) {
        std::sort(movingAvgVec.begin(), movingAvgVec.end(),
            [](const movingAvg& a, const movingAvg& b) {
                return a.last_updated_frame > b.last_updated_frame;
            });
        movingAvgVec.resize(MAX_MOVING_AVG_SIZE);
    }
}
#endif

void PDTImpl::initialize_tagger_callback(){
  tagger_init_cb = [this](bool status){
    if(!status){
      LOGV("VZ Debug: Initilization of Tagger is failed");
      this->init_done = false;
    }
    else{
      this->init_done = true;
      LOGV("VZ Debug: Initializing tagger done for %s", config->getModeAsString().c_str());
      try {
        if(this->init_cb != nullptr){
          this->init_cb(this->init_done);
        }
      } catch (std::exception& ex) {
        LOGV("VZ Debug: Exception - %s", ex.what());
        this->init_done = false;
      }
    }
  };
}

bool PDTImpl::initialize(Mode mode, char* model_base_path){
    std::lock_guard<std::mutex> guard(this->initialize_mtx);

#ifdef ANDROID_ARM_NEON
    LG<<"Initializing armneon used in preproc for nv21...";
#else
    LG<<"Initializing ...";
#endif
    LG<<"Models path :"<<model_base_path;
    config = std::make_shared<Config>();
    config->setMode(mode);
    config->setModelFilePath(model_base_path);
    config->addModule(ModuleProperty("aic_pet_detector", config));

    switch(config->getMode()){
      case vizpet::PetDetector::Mode::SALIENCY:
        config->setVersionFromModule("aic_pet_detector");
        break;
      case vizpet::PetDetector::Mode::SALIENCY_SYSTEM:
        config->setVersionFromModule("aic_pet_detector");
        break;
    }
    initialize_tagger_callback();
    TaggerFactory tagger_factory;
    try{
      tagger = tagger_factory.get_tagger(config,tagger_init_cb);
    }catch (std::exception& ex) {
      LG<<"VZ Debug: Exception - "<<ex.what();
      return false;
    }
    if(tagger){
        return true;
    }
    return false;
}

bool PDTImpl::initialize(void (*cb)(bool status),Mode mode, char* model_base_path){
    this->init_cb=cb;
    bool status=initialize(mode,model_base_path);
    #ifdef TEMPAVG
      if(execute_ocsort_tracker){
        delete execute_ocsort_tracker;
        execute_ocsort_tracker = nullptr;
      }
      m_frame_number = 0;
    #endif
    prev_frame_pet_boxes = 0;
    return status;
}


float PDTImpl::get_overlap_between_boxes(vizpet::Rectangle box1, vizpet::Rectangle box2) {
    return calculateIoU(box1, box2);
}

bool PDTImpl::execute(char* image_buffer, int width, int height, int image_rotation, ImageFormat image_format){
    LOGV("execute: image_rotation : [%d], width : [%d], height : [%d], image_format: [%d]",image_rotation,width,height,image_format);
    std::lock_guard<std::mutex> guard(this->execute_mtx);
    if (!this->init_done) {
        #ifdef DUMPBOX
          LOGV("VZ Debug: Execute called without proper init completion. Execute aborted !");
        #endif
        return false;
    }
    if(tagger == nullptr) return false;

    auto start_time = CURRENT_TIME;
    execute_with_track = false;

    int target_height,target_width;
    m_image_buffer = image_buffer;
    tagger->get_target_dimen(target_height,target_width);
    m_width = width;
    m_height = height;

    cv::Mat image = pdth::preprocess_for_detector(image_buffer, width, height,
                                                  target_width, target_height,
                                                  image_rotation, image_format);

    auto preprocess_finish = CURRENT_TIME;
    LG<<"VZ Debug: pre-processing image: time taken: "<< preprocess_finish - start_time <<" ms";

    #ifdef DUMPBOX
        pdth::dump_raw_image(image, "/data/vendor/camera/uod_original/%d.jpg", original_image_cnt++);
        pdth::dump_nv21_buffer(image_buffer, width, height, image_rotation,
                               "/data/vendor/camera/uod_original_camera/%d.jpg", original_image_cnt1++);
    #endif

    long long frame_detector_time_ms = 0;
    std::vector<vizpet::BoundingBox> boxes = pdth::run_detector(*tagger, image, frame_detector_time_ms);
    g_detector_execute_total_ms += frame_detector_time_ms;
    g_detector_execute_frame++;
    LG<<"VZ Debug: DETECTOR_TIME execute frame="<<g_detector_execute_frame
      <<" frame_time_ms="<<frame_detector_time_ms
      <<" cumulative_total_ms="<<g_detector_execute_total_ms;

    if(!boxes.empty()){
        std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);
        result_boxes = boxes;
        #ifdef DUMPBOX1
            detect_image_cnt++;
            pdth::dump_boxes_on_image(image, result_boxes,
                                      "/data/vendor/camera/uod/%d.jpg",
                                      detect_image_cnt,
                                      cv::Scalar(0,0,255), 3);
        #endif
        #ifdef DUMPBOX
        for(size_t i=0; i<result_boxes.size(); i++){
            LOGV("VZ Debug: execute before correct detected trackid : [%d],class: [%s], class id : [%d], score: [%f], left : [%d], top : [%d], bottom : [%d], right : [%d]",
                 result_boxes[i].trackid, result_boxes[i].tag.c_str(), result_boxes[i].tag_id,
                 result_boxes[i].score, result_boxes[i].location.left, result_boxes[i].location.top,
                 result_boxes[i].location.bottom, result_boxes[i].location.right);
        }
        #endif

        correct_roi_boxes(target_width,target_height,image_rotation,width,height);

        #ifdef DUMPBOX
        for(size_t i=0; i<result_boxes.size(); i++){
            LOGV("VZ Debug: execute after correct detected trackid : [%d],class: [%s], class id : [%d], score: [%f], left : [%d], top : [%d], bottom : [%d], right : [%d]",
                 result_boxes[i].trackid, result_boxes[i].tag.c_str(), result_boxes[i].tag_id,
                 result_boxes[i].score, result_boxes[i].location.left, result_boxes[i].location.top,
                 result_boxes[i].location.bottom, result_boxes[i].location.right);
        }
        #endif
    }
    else{
        LG<<"No boxes detected";
        result_boxes.clear();
    }
    auto execute_finish = CURRENT_TIME;
    LG<<"VZ Debug: Total Execute: time taken: "<<execute_finish - start_time <<" ms";
    return true;
}

void PDTImpl::generate_association_ids(char* image_buffer, const std::vector<vizpet::BoundingBox>& boxes, int width, int height){
    // Pre-association dump (filtered to pet/petface).
    #ifdef DUMPBOX
    {
        cv::Mat dumpImage_pre = vizpet_arm_neon::nv21_resize_convert_without_rotate(
            image_buffer, width, height, width, height, m_rotation);
        pre_assocaion_image_cnt++;
        pdth::dump_boxes_on_image(dumpImage_pre, boxes,
                                  "/data/vendor/camera/pre_association_detect/%d.jpg",
                                  pre_assocaion_image_cnt,
                                  cv::Scalar(0,0,255), 3,
                                  /*only_tag_ids=*/{3, 5},
                                  /*include_trackid=*/true);
    }
    #endif

    // Seed result_boxes with the input set, then run the pure association.
    result_boxes = boxes;
    pdth::associate_pet_face_eyes(result_boxes, PET_ID, PETFACE_ID, PET_EYES_ID);

    // Post-association dump.
    #ifdef DUMPBOX
    {
        cv::Mat dumpImage_post = vizpet_arm_neon::nv21_resize_convert_without_rotate(
            image_buffer, width, height, width, height, m_rotation);
        post_assocaion_image_cnt++;
        pdth::dump_boxes_on_image(dumpImage_post, result_boxes,
                                  "/data/vendor/camera/post_association_detect/%d.jpg",
                                  post_assocaion_image_cnt,
                                  cv::Scalar(0,0,255), 3,
                                  /*only_tag_ids=*/{3, 5},
                                  /*include_trackid=*/true);
    }
    #endif
}

bool PDTImpl::execute_with_tracking(char* image_buffer, int width, int height, int image_rotation, ImageFormat image_format){
    std::lock_guard<std::mutex> guard(this->execute_tracking_mtx);
    LOGV("execute_with_tracking: image_rotation : [%d], width : [%d], height : [%d], image_format: [%d]",image_rotation,width,height,image_format);
    if (!this->init_done) {
        LOGV("VZ Debug: Execute called without proper init completion. Execute aborted !");
        return false;
    }
    if(tagger == nullptr) return false;

    auto start_time = CURRENT_TIME;
    execute_with_track = true;

    m_frame_number++;

    #ifdef DUMPBOX
      LOGV("execute_with_tracking : m_frame_number : [%d]",m_frame_number);
    #endif

    if(!execute_ocsort_tracker){
      detect_org_img_cnt = 0;
      final_result_cnt = 0;
      g_detector_ewt_total_ms = 0;
    #ifdef TEMPAVG
      movingAvgVec.clear();
      movingAvgVec.shrink_to_fit();
    #endif
    }

    int target_height, target_width;
    m_image_buffer = image_buffer;
    tagger->get_target_dimen(target_height,target_width);
    m_width = width;
    m_height = height;
    m_rotation = image_rotation;
    m_image_format = image_format;

    #ifdef DUMPBOX1
    {
        cv::Mat dump_image = vizpet_arm_neon::nv21_resize_convert_without_rotate(
            image_buffer, width, height, target_width, target_height, image_rotation);
        pdth::dump_raw_image(dump_image, "/data/vendor/camera/uod_original_dump/%d.jpg", original_image_cnt++);
    }
    #endif

    cv::Mat image = pdth::preprocess_for_detector(image_buffer, width, height,
                                                  target_width, target_height,
                                                  image_rotation, image_format);

    #ifdef DUMPBOX1
        pdth::dump_raw_image(image, "/data/vendor/camera/uod_original_Post_dump/%d.jpg", original_image_post_cnt++);
    #endif

    long long frame_detector_time_ms = 0;
    std::vector<vizpet::BoundingBox> boxes = pdth::run_detector(*tagger, image, frame_detector_time_ms);
    g_detector_ewt_total_ms += frame_detector_time_ms;
    LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking frame="<<m_frame_number
      <<" frame_time_ms="<<frame_detector_time_ms
      <<" cumulative_total_ms="<<g_detector_ewt_total_ms;

    cv::Mat dumpImage;
    if(!boxes.empty()){
        std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);
        result_boxes = boxes;
        #ifdef DUMPBOX
        {
            wo_resize_detect_img_cnt++;
            pdth::dump_boxes_on_image(image, result_boxes,
                                      "/sdcard/uod_det_wo_corr/%d.jpg",
                                      wo_resize_detect_img_cnt,
                                      cv::Scalar(255,0,0), 3);
        }
        #endif
        correct_roi_boxes(target_width,target_height,image_rotation,width,height);
        #ifdef DUMPBOX
        {
            dumpImage = vizpet_arm_neon::nv21_resize_convert_without_rotate(
                image_buffer, width, height, width, height, image_rotation);
            detect_image_cnt++;
            pdth::dump_boxes_on_image(dumpImage, result_boxes,
                                      "/sdcard/uod_det_corr/%d.jpg",
                                      detect_image_cnt,
                                      cv::Scalar(0,0,255), 3,
                                      /*only_tag_ids=*/{4, 5});
        }
        #endif
    }

    Eigen::Vector2f img_info(width, height);
    Eigen::Vector2f img_size(width, height);
    auto update_empty_execute_tracker = [&](){
        if(!execute_ocsort_tracker) return;
        long long frame_tracker_time_ms = 0;
        pdth::update_tracker_empty(*execute_ocsort_tracker, img_info, img_size, frame_tracker_time_ms);
        g_exec_with_tracking_total_ms += frame_tracker_time_ms;
        LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking frame="<<m_frame_number
          <<" frame_time_ms="<<frame_tracker_time_ms
          <<" cumulative_total_ms="<<g_exec_with_tracking_total_ms;
    };

    if(!boxes.size()){
        LG<<"No boxes are detected for tracking";
        result_boxes.clear();
        update_empty_execute_tracker();
        return false;
    }
    const std::vector<vizpet::BoundingBox>& box_info = result_boxes;

    std::vector<int> track_indices = pdth::filter_indices_by_tag(box_info, {PET_ID, PERSON_ID});

    if(track_indices.empty()){
      update_empty_execute_tracker();
      result_boxes.clear();
      auto execute_finish = CURRENT_TIME;
      LG<<"VZ Debug: pdt Total execute_with_tracking frame="<<m_frame_number<<": time taken: "<<execute_finish - start_time <<" ms";
      return true;
    }

    if(!execute_ocsort_tracker){
      execute_ocsort_tracker = pdth::make_ocsort_tracker(make_default_ocsort_cfg(/*min_hits=*/1));
      g_exec_with_tracking_total_ms = 0;
    }

    Eigen::MatrixXf dets = pdth::build_dets_matrix(box_info, track_indices);

    auto tracker_start_time = CURRENT_TIME;
    auto tracks = execute_ocsort_tracker->update(dets, img_info, img_size);
    auto tracker_end_time = CURRENT_TIME;
    long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
    g_exec_with_tracking_total_ms += frame_tracker_time_ms;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking frame="<<m_frame_number
      <<" frame_time_ms="<<frame_tracker_time_ms
      <<" cumulative_total_ms="<<g_exec_with_tracking_total_ms;

    std::vector<bool> matched_boxes(track_indices.size(), false);
    const size_t total_dets = track_indices.size();
    size_t matched_count = 0;
    #ifdef DUMPBOX
      LOGV("VZ Debug: #tracks size from execute_with_tracking: [%lu], #dets: [%lu]", tracks.size(), track_indices.size());
    #endif

    for (const auto& track : tracks) {
        if (matched_count == total_dets) break;
        if (track.size() < 5) continue;

        int track_id = static_cast<int>(track(4));
        int best_idx = pdth::find_best_detection_for_track(
            track(0), track(1), track(2), track(3),
            box_info, track_indices, matched_boxes);
        if (best_idx < 0) continue;

        int result_idx = track_indices[best_idx];
        if ((size_t)result_idx >= result_boxes.size()) continue;

        matched_boxes[best_idx] = true;
        ++matched_count;
        result_boxes[result_idx].trackid = track_id;
        #ifdef DUMPBOX
          LOGV("VZ Debug: execute_with_tracking updated result_boxes[%d] with trackid = [%d]", result_idx, track_id);
        #endif
    }

    #ifdef TEMPAVG
    #ifdef DUMPBOX
      LOGV("VZ Debug: # of boxes detected from detector execute_with_tracking:[%d]", (int)box_info.size());
    #endif
    for (auto& avg : movingAvgVec) {
        avg.last_updated_frame = m_frame_number;
    }
    if (m_frame_number % 10 == 0) {
        cleanup_moving_averages();
    }
    #endif

    #ifdef DUMPBOX1
    {
        tmpavg_track_detect_image_cnt++;
        pdth::dump_boxes_on_image(dumpImage, result_boxes,
                                  "/data/vendor/camera/uod_detect_track_tmpavg/%d.jpg",
                                  tmpavg_track_detect_image_cnt,
                                  cv::Scalar(255,0,0), 3);
    }
    #endif
    #ifdef DUMPBOX
    {
        merge_track_detect_image_cnt++;
        pdth::dump_boxes_on_image(dumpImage, result_boxes,
                                  "/sdcard/uod_detect_track_merge/%d.jpg",
                                  merge_track_detect_image_cnt,
                                  cv::Scalar(255,255,0), 1,
                                  /*only_tag_ids=*/{4, 5});
    }
    #endif

    // Filter to person/pet with valid trackid, then sort by confidence.
    result_boxes.erase(
        std::remove_if(result_boxes.begin(), result_boxes.end(),
            [this](const vizpet::BoundingBox& box){
                return (box.tag_id != PET_ID && box.tag_id != PERSON_ID)
                    || box.trackid == -1;
            }),
        result_boxes.end());

    if(!result_boxes.empty())
        std::sort(result_boxes.begin(), result_boxes.end(), &pdth::confidence_comparator);

    auto execute_finish = CURRENT_TIME;
    LG<<"VZ Debug: pdt Total execute_with_tracking frame="<<m_frame_number<<": time taken: "<<execute_finish - start_time <<" ms";
    return true;
}

int PDTImpl::get_n_boxes(){
    if(!result_boxes.empty()){
        return result_boxes.size();
    }
    return 0;
}

bool PDTImpl::get_box_info(BoxInfo box_infos[], int n){
    std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);

    if(tagger == nullptr) return false;
    if(result_boxes.empty()) return false;

    if(n > this->get_n_boxes()){
        n = this->get_n_boxes();
    }

    #ifdef DUMPBOX
      LOGV("VZ Debug: get_box_info num boxes: [%d]", n);
    #endif
    for(int i=0; i<n; i++){
        box_infos[i].score          = result_boxes[i].score;
        box_infos[i].trackid        = result_boxes[i].trackid;
        box_infos[i].left           = result_boxes[i].location.left;
        box_infos[i].top            = result_boxes[i].location.top;
        box_infos[i].right          = result_boxes[i].location.right;
        box_infos[i].bottom         = result_boxes[i].location.bottom;
        box_infos[i].image_width    = result_boxes[i].image_size.width;
        box_infos[i].image_height   = result_boxes[i].image_size.height;

        if(result_boxes[i].tag_id == 5){
            box_infos[i].tag_class = vizpet::PetDetector::TagCategory::TAG_PET;
            box_infos[i].tag       = "pets";
        }
        else if(result_boxes[i].tag_id == 3){
            box_infos[i].tag_class = vizpet::PetDetector::TagCategory::TAG_PETFACE;
            box_infos[i].tag       = "petface";
        }
        else if(result_boxes[i].tag_id == 6){
            box_infos[i].tag_class = vizpet::PetDetector::TagCategory::TAG_PET_EYES;
            box_infos[i].tag       = "peteyes";
        }
        else{
            box_infos[i].tag_class = (vizpet::PetDetector::TagCategory)(result_boxes[i].tag_id);
            box_infos[i].tag       = (char*) result_boxes[i].tag.c_str();
        }
        LG << "VZ Debug: pdt get_box_info detected trackid : "<<box_infos[i].trackid
           <<", class id : "<<result_boxes[i].tag_id
           <<", score: "<<box_infos[i].score
           <<", left : "<<box_infos[i].left<<", top : "<<box_infos[i].top
           <<", right : "<<box_infos[i].right<<", bottom : "<<box_infos[i].bottom;
    }
    return true;
}

void PDTImpl::correct_roi_boxes(int target_width,int target_height,const int angular_rotation_clockwise,int width,int height){
    pdth::correct_roi_boxes(result_boxes, target_width, target_height,
                            angular_rotation_clockwise, width, height);
}

bool PDTImpl::inittracking(){
    ocsort::KalmanBoxTracker::count = 0;
    ocsort_tracker = pdth::make_ocsort_tracker(make_default_ocsort_cfg(/*min_hits=*/3));
    m_frame_number = 0;
    g_start_keep_tracking_total_ms = 0;
    g_detector_execute_total_ms = 0;
    g_detector_execute_frame = 0;
    return true;
}

void PDTImpl::deinittracking(){
    LG<<"VZ Debug PDTImpl::deinit_tracking ";
    if(ocsort_tracker){
        delete ocsort_tracker;
        ocsort_tracker = 0;
    }
    LG<<"VZ Debug: OCSORT_TRACKER_TIME start_keep_tracking VIDEO_TOTAL_ms="<<g_start_keep_tracking_total_ms;
    g_start_keep_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute VIDEO_TOTAL_ms="<<g_detector_execute_total_ms;
    g_detector_execute_total_ms = 0;
    g_detector_execute_frame = 0;
}

// Shared helper: run OCSort over all detected boxes, then fill outroi_info.
// Used by both execute_starttracking and execute_keeptracking.
namespace {
void run_ocsort_and_fill_outroi(ocsort::OCSort& tracker,
                                const std::vector<vizpet::BoundingBox>& box_info,
                                std::vector<vizpet::BoundingBox>& result_boxes,
                                int img_width, int img_height,
                                int frame_number,
                                long long& cumulative_ms,
                                trkRes& outroi_info,
                                const char* log_label) {
    int n_boxes = (int)box_info.size();
    Eigen::Vector2f img_info(img_width, img_height);
    Eigen::Vector2f img_size(img_width, img_height);

    Eigen::MatrixXf dets = pdth::build_dets_matrix(box_info);

    auto tracker_start_time = CURRENT_TIME;
    auto tracks = tracker.update(dets, img_info, img_size);
    auto tracker_end_time = CURRENT_TIME;
    long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
    cumulative_ms += frame_tracker_time_ms;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME "<<log_label<<" frame="<<frame_number
      <<" frame_time_ms="<<frame_tracker_time_ms
      <<" cumulative_total_ms="<<cumulative_ms;
    #ifdef DUMPBOX
      LOGV("VZ Debug: #tracks size : [%lu]", tracks.size());
    #endif

    for (const auto& track : tracks) {
        if (track.size() < 5) continue;
        int track_id = static_cast<int>(track(4));
        #ifdef DUMPBOX
          LOGV("VZ Debug: Track ID assigned: [%d]", track_id);
        #endif

        int best_idx = pdth::find_best_detection_for_track(
            track(0), track(1), track(2), track(3), box_info);
        if (best_idx < 0) best_idx = 0;
        float score   = box_info[best_idx].score;
        int   class_id = box_info[best_idx].tag_id;

        #ifdef DUMPBOX
          LOGV("VZ Debug: Track ID [%d] associated with class ID [%d], score [%f]", track_id, class_id, score);
        #endif

        outroi_info.Box[outroi_info.numOfBoxes].tag_class = pdth::class_id_to_tag_category(class_id);
        outroi_info.Box[outroi_info.numOfBoxes].ID        = track_id;
        outroi_info.Box[outroi_info.numOfBoxes].score     = score;
        outroi_info.Box[outroi_info.numOfBoxes].rect.left   = static_cast<int>(track(0));
        outroi_info.Box[outroi_info.numOfBoxes].rect.top    = static_cast<int>(track(1));
        outroi_info.Box[outroi_info.numOfBoxes].rect.right  = static_cast<int>(track(2));
        outroi_info.Box[outroi_info.numOfBoxes].rect.bottom = static_cast<int>(track(3));

        #ifdef DUMPBOX
          LOGV("VZ Debug: Final track box - ID: [%d], class: [%d], score: [%f], left: [%d], top: [%d], right: [%d], bottom: [%d]",
               outroi_info.Box[outroi_info.numOfBoxes].ID,
               outroi_info.Box[outroi_info.numOfBoxes].tag_class,
               outroi_info.Box[outroi_info.numOfBoxes].score,
               outroi_info.Box[outroi_info.numOfBoxes].rect.left,
               outroi_info.Box[outroi_info.numOfBoxes].rect.top,
               outroi_info.Box[outroi_info.numOfBoxes].rect.right,
               outroi_info.Box[outroi_info.numOfBoxes].rect.bottom);
        #endif

        if ((size_t)best_idx < result_boxes.size()) {
            result_boxes[best_idx].trackid = track_id;
            #ifdef DUMPBOX
              LOGV("VZ Debug: Updated result_boxes[%d] with trackid = [%d]", best_idx, track_id);
            #endif
        }

        outroi_info.numOfBoxes++;
    }

    #ifdef DUMPBOX
      LOGV("VZ Debug: Total boxes tracked in this frame: [%d]", outroi_info.numOfBoxes);
    #endif
}
} // namespace

bool PDTImpl::execute_starttracking(char* image_buffer,
                int width, int height,
                int image_rotation, int orientation,
                ImageFormat image_format,
                int touch_x, int touch_y, trkRes& outroi_info){
    inittracking();
    #ifdef DUMPBOX
      LOGV("VZ Debug PDTImpl::execute_starttracking, width=[%d], height=[%d]", width, height);
    #endif
    trackingstopped = false;
    m_orientation = orientation;
    m_imgWidth = width;
    m_imgheight = height;
    m_rotation = image_rotation;
    m_image_format = image_format;
    m_touch_x = -1;
    m_touch_y = -1;

    outroi_info.numOfBoxes = 0;

    bool execute_status = execute(image_buffer, width, height, image_rotation, image_format);
    #ifdef DUMPBOX
      LOGV("VZ Debug execute_starttracking Execute status: =[%s]", execute_status ? "true": "failed");
    #endif
    if(!execute_status){
        #ifdef DUMPBOX
          LOGV("VZ Debug Execution of detection failed\n");
        #endif
        return false;
    }
    int n_boxes = get_n_boxes();
    const std::vector<vizpet::BoundingBox>& box_info = getresultboxes();
    if(!box_info.size()){
        #ifdef DUMPBOX
          LOGV("VZ Debug No boxes are detected for tracking");
        #endif
        return false;
    }
    #ifdef DUMPBOX
      LOGV("VZ Debug: # of boxes detected from detector: [%d]", n_boxes);
    #endif
    auto start_time = CURRENT_TIME;

    run_ocsort_and_fill_outroi(*ocsort_tracker, box_info, result_boxes,
                               width, height, m_frame_number,
                               g_start_keep_tracking_total_ms, outroi_info,
                               "execute_starttracking");

    #ifdef TEMPAVG
    for(auto movingAvg : movingAvgVec){
        movingAvg.counter = 0;
        movingAvg.trackid = 0;
    }
    #endif
    m_frame_number += 1;
    trackingstarted = true;
    auto execute_finish = CURRENT_TIME;
    #ifdef DUMPBOX
      LOGV("VZ Debug: Total execute_starttracking: time taken: [%lld]ms", execute_finish - start_time);
    #endif
    return true;
}

bool PDTImpl::execute_keeptracking(char* image_buffer, int image_rotation, trkRes& outroi_info){
    if(!trackingstarted || trackingstopped) return false;
    #ifdef DUMPBOX
      LOGV("VZ Debug ObjectTrackerImpl::keeptracking");
    #endif
    outroi_info.numOfBoxes = 0;
    bool execute_status = execute(image_buffer, m_imgWidth, m_imgheight, m_rotation, m_image_format);
    #ifdef DUMPBOX
      LOGV("VZ Debug execute_keeptracking Execute status: =[%s]", execute_status ? "true": "failed");
    #endif
    if(!execute_status){
        LG<<"Execution of detection failed\n";
        return false;
    }
    int n_boxes = get_n_boxes();
    const std::vector<vizpet::BoundingBox>& box_info = getresultboxes();
    if(!box_info.size()){
        LG<<"No boxes are detected for tracking";
        return false;
    }
    #ifdef DUMPBOX
      LOGV("VZ Debug: # of boxes detected from detector: [%d]", n_boxes);
    #endif
    auto start_time = CURRENT_TIME;

    run_ocsort_and_fill_outroi(*ocsort_tracker, box_info, result_boxes,
                               m_imgWidth, m_imgheight, m_frame_number,
                               g_start_keep_tracking_total_ms, outroi_info,
                               "execute_keeptracking");

    m_frame_number += 1;
    auto execute_finish = CURRENT_TIME;
    #ifdef DUMPBOX
      LOGV("VZ Debug: Total keep_starttracking: time taken: [%lld]ms", execute_finish - start_time);
    #endif
    return true;
}

bool PDTImpl::stoptracking(){
    LG<<"VZ Debug ObjectTrackerImpl::stoptracking";
    trackingstarted = false;
    trackingstopped = true;
    return true;
}

void PDTImpl::resettracking(){
    LG<<"VZ Debug ObjectTrackerImpl::resettracking";
    trackingstarted = false;
    trackingstopped = true;
    if(ocsort_tracker){
        delete ocsort_tracker;
        ocsort_tracker = 0;
    }
    LG<<"VZ Debug: OCSORT_TRACKER_TIME start_keep_tracking VIDEO_TOTAL_ms="<<g_start_keep_tracking_total_ms;
    g_start_keep_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute VIDEO_TOTAL_ms="<<g_detector_execute_total_ms;
    g_detector_execute_total_ms = 0;
    g_detector_execute_frame = 0;
}

void PDTImpl::reset_with_tracking(){
    LG<<"VZ Debug ObjectTrackerImpl::reset_with_tracking";
    if(execute_ocsort_tracker){
        delete execute_ocsort_tracker;
        execute_ocsort_tracker = nullptr;
    }
    ocsort::KalmanBoxTracker::count = 0;
    #ifdef TEMPAVG
        movingAvgVec.clear();
        movingAvgVec.shrink_to_fit();
    #endif
    m_frame_number = 0;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_exec_with_tracking_total_ms;
    g_exec_with_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_detector_ewt_total_ms;
    g_detector_ewt_total_ms = 0;
}
