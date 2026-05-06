

#include "pdt_impl.hpp"
#include "sys/stat.h"
#include <limits>
#include <set>
#include <algorithm>

namespace {
constexpr float kExecuteTrackingDetThresh = 0.3f;
constexpr int kExecuteTrackingTrackBuffer = 30;
constexpr int kExecuteTrackingDeltaT = 3;
constexpr float kExecuteTrackingIouThresh = 0.5f;
constexpr float kExecuteTrackingInertia = 0.2f;

long long g_exec_with_tracking_total_ms = 0;
long long g_start_keep_tracking_total_ms = 0;

long long g_detector_ewt_total_ms = 0;
long long g_detector_execute_total_ms = 0;
long long g_detector_execute_frame = 0;
}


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
    // Optional: Also shrink to fit if you want to release memory immediately
    movingAvgVec.shrink_to_fit();
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_exec_with_tracking_total_ms;
    g_exec_with_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_detector_ewt_total_ms;
    g_detector_ewt_total_ms = 0;
}
#endif


#ifdef TEMPAVG  //added by me to reduce the unneesary cluttering of MovingAverages when the frames in the video are lot 
void PDTImpl::cleanup_moving_averages() {
    // Remove stale entries (not updated for 50+ frames)
    int current_frame = m_frame_number;
    movingAvgVec.erase(
        std::remove_if(movingAvgVec.begin(), movingAvgVec.end(),
            [current_frame](const movingAvg& avg) {
                return (current_frame - avg.last_updated_frame) > 50;
            }),
        movingAvgVec.end()
    );
    
    // Limit vector size to prevent unbounded growth
    if (movingAvgVec.size() > MAX_MOVING_AVG_SIZE) {
        // Sort by last_updated_frame (newest first)
        std::sort(movingAvgVec.begin(), movingAvgVec.end(),
            [](const movingAvg& a, const movingAvg& b) {
                return a.last_updated_frame > b.last_updated_frame;
            });
        // Keep only the newest entries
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


 bool confidenceComparator(vizpet::BoundingBox box1, vizpet::BoundingBox box2){
  return box2.score < box1.score;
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
    cv::Mat image;
    if(image_format==vizpet::PetDetector::ImageFormat::NV12){
      //todo add neon optimization
      image = nv_convert_resize_rotate(image_buffer,width,height,target_width,target_height,image_rotation,image_format);
    }
    else if(image_format==vizpet::PetDetector::ImageFormat::NV21){
      //This is done so that image orientation is resized and corrected before its passed to tagger
      #ifdef ANDROID_ARM_NEON
            image = vizpet_arm_neon::nv21_resize_convert_rotate(image_buffer, width, height, target_width, target_height, image_rotation);
        #else
            image = nv_convert_resize_rotate(image_buffer,width,height,target_width,target_height,image_rotation,image_format);
        #endif
    }
    else{
      //rest of the image types
      image = get_bgr_mat_from_buffer(image_buffer, width, height, image_format,target_width,target_height);
      image = rotate_image(image, image_rotation);
    }
    auto preprocess_finish = CURRENT_TIME;
    LG<<"VZ Debug: pre-processing image: time taken: "<< preprocess_finish - start_time <<" ms";
    std::vector<vizpet::BoundingBox> boxes;
     #ifdef DUMPBOX //Input image with detector boxes ; need to keep tese dumps on always
            {
              LG << "dump original boxes";
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod_original/%d.jpg", original_image_cnt++);
                //sprintf(buffer, "/sdcard/camera5/%d.jpg", detectorImageCounter);
                imwrite(buffer, image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                    
            }
            #endif //DUMPBOX
    #ifdef DUMPBOX //Input image with detector boxes ; need to keep tese dumps on always
            {
              cv::Mat original_image = vizpet_arm_neon::nv21_resize_convert_without_rotate(image_buffer, width, height, width, height, image_rotation);
              LG << "dump original boxes";
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod_original_camera/%d.jpg", original_image_cnt1++);
                //sprintf(buffer, "/sdcard/camera5/%d.jpg", detectorImageCounter);
                imwrite(buffer, original_image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                    
            }
            #endif //DUMPBOX
    auto detector_start_time = CURRENT_TIME;
    boxes = tagger->get_boxes(image);
    auto detector_end_time = CURRENT_TIME;
    long long frame_detector_time_ms = detector_end_time - detector_start_time;
    g_detector_execute_total_ms += frame_detector_time_ms;
    g_detector_execute_frame++;
    LG<<"VZ Debug: DETECTOR_TIME execute frame="<<g_detector_execute_frame
      <<" frame_time_ms="<<frame_detector_time_ms
      <<" cumulative_total_ms="<<g_detector_execute_total_ms;
    for(auto &hooks : tagger->bounding_box_hooks){
        boxes=hooks(boxes,{});
    }
    if(!boxes.empty()){
        std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);
        result_boxes = boxes;
        #ifdef DUMPBOX1 //Input image with detector boxes ; need to keep tese dumps on always
            {
              LG << "dump detector boxes";
              detect_image_cnt++;
              for(int i=0; i<result_boxes.size(); i++){
                //cv::resize(image,image,cv::Size(target_width,target_height));
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod/%d.jpg", detect_image_cnt);
                //sprintf(buffer, "/sdcard/camera5/%d.jpg", detectorImageCounter);
                rectangle(image, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(0,0,255), 3);
                std::string detectorStr = std::to_string(result_boxes[i].tag_id).append("_").append(std::to_string(result_boxes[i].score));
                putText(image,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255),3);
                imwrite(buffer, image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
              }      
            }
            #endif //DUMPBOX
            #ifdef DUMPBOX 
            for(int i =0 ;i <result_boxes.size();i++){
                LOGV("VZ Debug: execute before correct detected trackid : [%d],class: [%s], class id : [%d], score: [%f], left : [%d], top : [%d], bottom : [%d], right : [%d]", result_boxes[i].trackid, result_boxes[i].tag.c_str(), result_boxes[i].tag_id, result_boxes[i].score, result_boxes[i].location.left,result_boxes[i].location.top,result_boxes[i].location.bottom,result_boxes[i].location.right);

            }
            #endif //DUMPBOX

        correct_roi_boxes(target_width,target_height,image_rotation,width,height);
        #ifdef DUMPBOX
        for(int i =0 ;i <result_boxes.size();i++){
                LOGV("VZ Debug: execute after correct detected trackid : [%d],class: [%s], class id : [%d], score: [%f], left : [%d], top : [%d], bottom : [%d], right : [%d]", result_boxes[i].trackid, result_boxes[i].tag.c_str(), result_boxes[i].tag_id, result_boxes[i].score, result_boxes[i].location.left,result_boxes[i].location.top,result_boxes[i].location.bottom,result_boxes[i].location.right);
        }
        #endif //DUMPBOX
         
    }
    else{   
        LG<<"No boxes detected";
        result_boxes.clear();
    }
    auto execute_finish = CURRENT_TIME;
    LG<<"VZ Debug: Total Execute: time taken: "<<execute_finish - start_time <<" ms";
    return true;
}
bool compare_scores(vizpet::BoundingBox& box1, vizpet::BoundingBox& box2) {
    return box1.score > box2.score;
}

vizpet::BoundingBox find_max_score_box(std::vector<vizpet::BoundingBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), compare_scores);
    return boxes[0];
}

bool check_bounding_box_contains(vizpet::BoundingBox& box1, std::vector<vizpet::BoundingBox>& boxes){
    for(auto& box2 : boxes){
        if(box1.location.left == box2.location.left && box1.location.top == box2.location.top && box1.location.right == box2.location.right && box1.location.bottom == box2.location.bottom){
            return true;
        }
    }
    return false;
}

void PDTImpl::generate_association_ids(char* image_buffer,const std::vector<vizpet::BoundingBox>& boxes, int width, int height){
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
    std::vector<vizpet::BoundingBox> final_boxes;
    float iou_threshold = 0.80;
    for(int i =0;i<boxes.size();i++){
        if(boxes[i].tag_id == 5){
            pet_boxes.push_back(boxes[i]);
        }else if(boxes[i].tag_id == 3){
            pet_face_boxes.push_back(boxes[i]);
        }else if(boxes[i].tag_id == 6){
            pet_eyes_boxes.push_back(boxes[i]);
        }else{
            other_boxes.push_back(boxes[i]);
        }
    }
     #ifdef DUMPBOX
            cv::Mat dumpImage_pre;
              dumpImage_pre = vizpet_arm_neon::nv21_resize_convert_without_rotate(image_buffer, width, height, width, height, m_rotation);
            {
              LG << "dump detector boxes";
              pre_assocaion_image_cnt++;
              for(int i=0; i<boxes.size(); i++){
                if(boxes[i].tag_id == 3 || boxes[i].tag_id == 5){
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/pre_association_detect/%d.jpg", pre_assocaion_image_cnt);
                rectangle(dumpImage_pre, cv::Point(boxes[i].location.left,boxes[i].location.top), cv::Point(boxes[i].location.right,boxes[i].location.bottom), cv::Scalar(0,0,255), 3);
                std::string detectorStr = (std::to_string(boxes[i].trackid)).append("_").append(std::to_string(boxes[i].tag_id)).append("_").append(std::to_string(boxes[i].score));
                putText(dumpImage_pre,detectorStr,cv::Point(boxes[i].location.left, boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255),3);
                imwrite(buffer, dumpImage_pre);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                }
              }      
            }
            #endif
    for (vizpet::BoundingBox& pet_box : pet_boxes) {
      overlapping_petface_boxes.clear();
        for(int i =0; i<pet_face_boxes.size();i++){
            int overlap = ROIUtils::check_overlap_box(pet_box.location, pet_face_boxes[i].location,0.85);
            if (overlap != -1) {
                overlapping_petface_boxes.push_back(pet_face_boxes[i]);
                total_overlapping_petface_boxes.push_back(pet_face_boxes[i]);
            }
        }
        if(overlapping_petface_boxes.size() ==1){
          if(pet_face_final_boxes.empty()){
            pet_face_final_boxes.push_back(overlapping_petface_boxes[0]);
          }else{
            if(!check_bounding_box_contains(overlapping_petface_boxes[0], pet_face_final_boxes)){
                pet_face_final_boxes.push_back(overlapping_petface_boxes[0]);
              }
          }
      
        }
        else if (overlapping_petface_boxes.size() > 1) {
            vizpet::BoundingBox merged_box = find_max_score_box(overlapping_petface_boxes);
            if(pet_face_final_boxes.empty()){
                pet_face_final_boxes.push_back(merged_box);
            }else {
              if(!check_bounding_box_contains(merged_box, pet_face_final_boxes)){
                pet_face_final_boxes.push_back(merged_box);
              }
            }
        }

    }
    for (int i =0;i < pet_face_boxes.size();i++){
        if(!check_bounding_box_contains(pet_face_boxes[i], total_overlapping_petface_boxes)){
            pet_face_final_boxes.push_back(pet_face_boxes[i]);
        }
    }
    for(int i = 0; i < pet_boxes.size(); i++){
        if(pet_boxes[i].trackid == -1) continue;
        for(int j =0; j<pet_face_final_boxes.size(); j++){
            int overlap = ROIUtils::check_overlap_box(pet_boxes[i].location, pet_face_final_boxes[j].location,0.85);
            if(overlap != -1){
                pet_face_final_boxes[j].trackid = pet_boxes[i].trackid;
                break;
            }
        }
    }

    for (vizpet::BoundingBox& pet_face_box : pet_face_boxes) {
      overlapping_pet_eye_boxes.clear();
        for(int i =0; i<pet_eyes_boxes.size();i++){
            int overlap = ROIUtils::check_overlap_box(pet_face_box.location, pet_eyes_boxes[i].location,0.85);
            if (overlap != -1) {
                overlapping_pet_eye_boxes.push_back(pet_eyes_boxes[i]);
                total_overlapping_pet_eye_boxes.push_back(pet_eyes_boxes[i]);
            }
        }
        if(overlapping_pet_eye_boxes.size() ==1){
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
        }
        else if(overlapping_pet_eye_boxes.size() ==2){
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[1]);
        }
        else if (overlapping_pet_eye_boxes.size() > 2) {
            std::sort(overlapping_pet_eye_boxes.begin(), overlapping_pet_eye_boxes.end(), compare_scores);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[0]);
            pet_eye_final_boxes.push_back(overlapping_pet_eye_boxes[1]);
        }

    }
    for(int i = 0; i < pet_face_final_boxes.size(); i++){
        if(pet_face_final_boxes[i].trackid == -1) continue;
        for(int j =0; j<pet_eye_final_boxes.size(); j++){
            int overlap = ROIUtils::check_overlap_box(pet_face_final_boxes[i].location, pet_eye_final_boxes[j].location,0.85);
            if(overlap != -1){
                pet_eye_final_boxes[j].trackid = pet_face_final_boxes[i].trackid;
            }
        }
    }
    result_boxes.clear();
    for (const auto& box : pet_boxes) {
        result_boxes.push_back(box);
    }
    for (const auto& box : pet_face_final_boxes) {
        result_boxes.push_back(box);
    }
    for (const auto& box : pet_eye_final_boxes) {
        result_boxes.push_back(box);
    }
    for (const auto& box : other_boxes) {
        result_boxes.push_back(box);
    }
    #ifdef DUMPBOX
            cv::Mat dumpImage_post;
              dumpImage_post = vizpet_arm_neon::nv21_resize_convert_without_rotate(image_buffer, width, height, width, height, m_rotation);
            {
              LG << "dump detector boxes";
              post_assocaion_image_cnt++;
              for(int i=0; i<result_boxes.size(); i++){
                if(result_boxes[i].tag_id == 3 || result_boxes[i].tag_id == 5){
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/post_association_detect/%d.jpg", post_assocaion_image_cnt);
                rectangle(dumpImage_post, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(0,0,255), 3);
                std::string detectorStr = (std::to_string(result_boxes[i].trackid)).append("_").append(std::to_string(result_boxes[i].tag_id)).append("_").append(std::to_string(result_boxes[i].score));
                putText(dumpImage_post,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255),3);
                imwrite(buffer, dumpImage_post);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                }
              }      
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
      // Optional: Also shrink to fit if you want to release memory immediately
      movingAvgVec.shrink_to_fit();
    #endif
    }

    int target_height,target_width;
    m_image_buffer = image_buffer;
    tagger->get_target_dimen(target_height,target_width);
    m_width = width;
    m_height = height;
    m_rotation = image_rotation;
    m_image_format = image_format;
    cv::Mat image;
    #ifdef DUMPBOX1
            {
              cv::Mat dump_image;
              dump_image = vizpet_arm_neon::nv21_resize_convert_without_rotate(image_buffer, width, height, target_width, target_height, image_rotation);
              LG << "dump original boxes";
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod_original_dump/%d.jpg", original_image_cnt++);
                imwrite(buffer, dump_image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                    
            }
            #endif
    if(image_format==vizpet::PetDetector::ImageFormat::NV12){
      image = nv_convert_resize_rotate(image_buffer,width,height,target_width,target_height,image_rotation,image_format);
    }
    else if(image_format==vizpet::PetDetector::ImageFormat::NV21){
      #ifdef ANDROID_ARM_NEON
            image = vizpet_arm_neon::nv21_resize_convert_rotate(image_buffer, width, height, target_width, target_height, image_rotation);
        #else
            image = nv_convert_resize_rotate(image_buffer,width,height,target_width,target_height,image_rotation,image_format);
        #endif
    }
    else{
      image = get_bgr_mat_from_buffer(image_buffer, width, height, image_format,target_width,target_height);
      image = rotate_image(image, image_rotation);
    }

    #ifdef DUMPBOX1
            {
              LG << "dump original boxes";
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod_original_Post_dump/%d.jpg", original_image_post_cnt++);
                imwrite(buffer, image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                    
            }
            #endif
    std::vector<vizpet::BoundingBox> boxes;

      auto detector_start_time = CURRENT_TIME;
      boxes = tagger->get_boxes(image);
      auto detector_end_time = CURRENT_TIME;
      long long frame_detector_time_ms = detector_end_time - detector_start_time;
      g_detector_ewt_total_ms += frame_detector_time_ms;
      LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking frame="<<m_frame_number
        <<" frame_time_ms="<<frame_detector_time_ms
        <<" cumulative_total_ms="<<g_detector_ewt_total_ms;
      for(auto &hooks : tagger->bounding_box_hooks){
        boxes=hooks(boxes,{});
      }
      cv::Mat dumpImage;
      if(!boxes.empty()){
        std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);
        result_boxes = boxes;
        #ifdef DUMPBOX
            {
              LG << "dump detector";
              wo_resize_detect_img_cnt++;
              for(int i=0; i<result_boxes.size(); i++){
                char buffer[100];
                sprintf(buffer, "/sdcard/uod_det_wo_corr/%d.jpg", wo_resize_detect_img_cnt);
                rectangle(image, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(255,0,0), 3);
                std::string detectorStr = std::to_string(result_boxes[i].tag_id).append("_").append(std::to_string(result_boxes[i].score));
                putText(image,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255,0,0),3);
                imwrite(buffer, image);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
              }      
            }
            #endif    
        correct_roi_boxes(target_width,target_height,image_rotation,width,height);
        #ifdef DUMPBOX
            
              dumpImage = vizpet_arm_neon::nv21_resize_convert_without_rotate(image_buffer, width, height, width, height, image_rotation);
            {
              LG << "dump detector boxes";
              detect_image_cnt++;
              for(int i=0; i<result_boxes.size(); i++){
                if(result_boxes[i].tag_id == 4 || result_boxes[i].tag_id == 5){
                char buffer[100];
                sprintf(buffer, "/sdcard/uod_det_corr/%d.jpg", detect_image_cnt);
                rectangle(dumpImage, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(0,0,255), 3);
                std::string detectorStr = std::to_string(result_boxes[i].tag_id).append("_").append(std::to_string(result_boxes[i].score));
                putText(dumpImage,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255),3);
                imwrite(buffer, dumpImage);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                }
              }      
            }
            #endif
      }
      Eigen::Vector2f img_info(width, height);
      Eigen::Vector2f img_size(width, height);
      auto update_empty_execute_tracker = [&](){
        if(!execute_ocsort_tracker){
          return;
        }
        Eigen::MatrixXf empty_dets(0, 5);
        auto tracker_start_time = CURRENT_TIME;
        execute_ocsort_tracker->update(empty_dets, img_info, img_size);
        auto tracker_end_time = CURRENT_TIME;
        long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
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

      std::vector<int> track_indices;
      track_indices.reserve(box_info.size());
      for(int i = 0; i < box_info.size(); i++){
        if(box_info[i].tag_id == PET_ID || box_info[i].tag_id == PERSON_ID){
          track_indices.push_back(i);
        }
      }

      if(track_indices.empty()){
        update_empty_execute_tracker();
        result_boxes.clear();
        auto execute_finish = CURRENT_TIME;
        LG<<"VZ Debug: pdt Total execute_with_tracking frame="<<m_frame_number<<": time taken: "<<execute_finish - start_time <<" ms";
        return true;
      }

      if(!execute_ocsort_tracker){
        execute_ocsort_tracker = new ocsort::OCSort(
          kExecuteTrackingDetThresh,
          kExecuteTrackingTrackBuffer,
          1,
          kExecuteTrackingIouThresh,
          kExecuteTrackingDeltaT,
          "iou",
          kExecuteTrackingInertia,
          false);
        g_exec_with_tracking_total_ms = 0;
      }

      Eigen::MatrixXf dets(track_indices.size(), 5);
      for(int i = 0; i < track_indices.size(); i++){
        int idx = track_indices[i];
        dets(i, 0) = box_info[idx].location.left;
        dets(i, 1) = box_info[idx].location.top;
        dets(i, 2) = box_info[idx].location.right;
        dets(i, 3) = box_info[idx].location.bottom;
        dets(i, 4) = box_info[idx].score;
      }

      auto tracker_start_time = CURRENT_TIME; 
      auto tracks = execute_ocsort_tracker->update(dets, img_info, img_size);
      auto tracker_end_time = CURRENT_TIME;  
      long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
      g_exec_with_tracking_total_ms += frame_tracker_time_ms;  // global variable to sum up the time duration for the frames 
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
        if (track.size() < 5) {
          continue;
        }

        int track_id = static_cast<int>(track(4));
        float tx1 = track(0), ty1 = track(1), tx2 = track(2), ty2 = track(3);
        float best_dist = std::numeric_limits<float>::max();
        int best_idx = -1;

        for (int j = 0; j < track_indices.size(); j++) {    // associating unmatched detections with the tracking ids
          if (matched_boxes[j]) {
            continue;
          }
          int box_idx = track_indices[j];
          float dx1 = tx1 - box_info[box_idx].location.left;
          float dy1 = ty1 - box_info[box_idx].location.top;
          float dx2 = tx2 - box_info[box_idx].location.right;
          float dy2 = ty2 - box_info[box_idx].location.bottom;
          float dist = dx1*dx1 + dy1*dy1 + dx2*dx2 + dy2*dy2;
          if (dist < best_dist) {
            best_dist = dist;
            best_idx = j;
          }
        }

        if (best_idx < 0) {
          continue;
        }

        int result_idx = track_indices[best_idx];
        if (result_idx >= result_boxes.size()) {
          continue;
        }

        matched_boxes[best_idx] = true;
        ++matched_count;
        result_boxes[result_idx].trackid = track_id;
        #ifdef DUMPBOX
          LOGV("VZ Debug: execute_with_tracking updated result_boxes[%d] with trackid = [%d]", result_idx, track_id);
        #endif
      }

      // execute_with_tracking only returns person and pet tracks, so skip pet-part association work.
      // #ifdef TEMPAVG
      //   #ifdef DUMPBOX
      //     LOGV("VZ Debug: # of boxes detected from detector execute_with_tracking: [%d]", box_info.size());
      //   #endif
      //   std::vector<vizpet::BoundingBox> temp_result_box_info ;
      //   if(movingAvgVec.size()){
      //   movingAvgVec.clear();
      //   }
      // #endif


      #ifdef TEMPAVG 
      #ifdef DUMPBOX
      LOGV("VZ Debug: # of boxes detected from detector execute_with_tracking:[%d]", box_info.size());
      #endif
      std::vector<vizpet::BoundingBox> temp_result_box_info;

      // Update last_updated_frame for existing entries before processing
    for (auto& avg : movingAvgVec) {
        avg.last_updated_frame = m_frame_number;
    }
       if (m_frame_number % 10 == 0) {
        cleanup_moving_averages();
    }
      #endif
      
      #ifdef DUMPBOX1
            {
              LG << "dump detector_tracker boxes";
              bool increament_tmpavg_track_detect_count = true;
              if(increament_tmpavg_track_detect_count){
                tmpavg_track_detect_image_cnt++;
                increament_tmpavg_track_detect_count = false;
              }
              for(int i=0; i<result_boxes.size(); i++){
                char buffer[100];
                sprintf(buffer, "/data/vendor/camera/uod_detect_track_tmpavg/%d.jpg", tmpavg_track_detect_image_cnt);
                rectangle(dumpImage, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(255,0,0), 3);
                std::string detectorStr = std::to_string(result_boxes[i].tag_id).append("_").append(std::to_string(result_boxes[i].score));
                putText(dumpImage,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255,0,0),3);
                imwrite(buffer, dumpImage);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
              }      
            }
            #endif
      #ifdef DUMPBOX
            {
              LG << "dump detector_tracker boxes";
              merge_track_detect_image_cnt++;
              for(int i=0; i<result_boxes.size(); i++){
                if(result_boxes[i].tag_id == 4 || result_boxes[i].tag_id == 5){
                char buffer[100];
                sprintf(buffer, "/sdcard/uod_detect_track_merge/%d.jpg", merge_track_detect_image_cnt);
                rectangle(dumpImage, cv::Point(result_boxes[i].location.left,result_boxes[i].location.top), cv::Point(result_boxes[i].location.right,result_boxes[i].location.bottom), cv::Scalar(255,255,0), 1);
                std::string detectorStr = std::to_string(result_boxes[i].tag_id).append("_").append(std::to_string(result_boxes[i].score));
                putText(dumpImage,detectorStr,cv::Point(result_boxes[i].location.left, result_boxes[i].location.top), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255,255,0),1);
                imwrite(buffer, dumpImage);
                if(-1 == chmod(buffer,0777)){
                LG << "no chmod";
                }
                }
              }      
            }
            #endif
    //}

      // Filter first, then sort: avoids sorting boxes we are about to discard.
      result_boxes.erase(
        std::remove_if(result_boxes.begin(), result_boxes.end(),
          [this](const vizpet::BoundingBox& box){
            return (box.tag_id != PET_ID && box.tag_id != PERSON_ID)
                || box.trackid == -1;
          }),
        result_boxes.end());

	  if(!result_boxes.empty())
		  sort(result_boxes.begin(),result_boxes.end(), &confidenceComparator);

    auto execute_finish = CURRENT_TIME;
    LG<<"VZ Debug: pdt Total execute_with_tracking frame="<<m_frame_number<<": time taken: "<<execute_finish - start_time <<" ms";
    return true;
}

int  PDTImpl::get_n_boxes(){
    if(!result_boxes.empty()){
        return result_boxes.size();
      }
    return 0;
}

bool PDTImpl::get_box_info(BoxInfo box_infos[], int n){
    std::lock_guard<std::mutex> guard_extraction(this->result_extraction_mtx);

    if(tagger == nullptr) return false; 
      if(result_boxes.empty()){
        return false;
      }
      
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
          box_infos[i].tag_class      = vizpet::PetDetector::TagCategory::TAG_PET;
          box_infos[i].tag            = "pets";
        }
        else if(result_boxes[i].tag_id == 3){
          box_infos[i].tag_class      = vizpet::PetDetector::TagCategory::TAG_PETFACE;
          box_infos[i].tag            = "petface";
        }
        else if(result_boxes[i].tag_id == 6){
          box_infos[i].tag_class      = vizpet::PetDetector::TagCategory::TAG_PET_EYES;
          box_infos[i].tag            = "peteyes";
        }
        else{
          box_infos[i].tag_class      = (vizpet::PetDetector::TagCategory)(result_boxes[i].tag_id);
          box_infos[i].tag            = (char*) result_boxes[i].tag.c_str();
        }
          LG << "VZ Debug: pdt get_box_info detected trackid : "<<box_infos[i].trackid<<", class id : "<<result_boxes[i].tag_id<<", score: "<<box_infos[i].score<<", left : "<<box_infos[i].left<<", top : "<<box_infos[i].top<<", right : "<<box_infos[i].right<<", bottom : "<<box_infos[i].bottom;
      }
      return true;
}

vizpet::Rectangle rotation_corrected_roi(vizpet::Rectangle roi,int width,int height,const int angular_clockwise_rotation){
  vizpet::Rectangle bounds({roi.left, roi.top,
                roi.right, roi.bottom});
  int image_width  = width;
  int image_height = height;
  switch(angular_clockwise_rotation){
    case 270:
      bounds = {bounds.top, image_height - bounds.right, bounds.bottom, image_height - bounds.left};
      break;
    case 180:
      bounds = {image_width - bounds.right, image_height - bounds.bottom, image_width - bounds.left, image_height - bounds.top};
      break;
    case 90:
      bounds = {image_width - bounds.bottom, bounds.left, image_width - bounds.top, bounds.right};
      break;
  }
  return bounds;
}

void PDTImpl::correct_roi_boxes(int target_width,int target_height,const int angular_rotation_clockwise,int width,int height){
  for(int i=0;i<result_boxes.size();i++){
    vizpet::Rectangle region=rotation_corrected_roi(vizpet::Rectangle(result_boxes[i].location.left,
                                            result_boxes[i].location.top,
                                            result_boxes[i].location.right,
                                            result_boxes[i].location.bottom),
                                            target_width,target_height,angular_rotation_clockwise);


    result_boxes[i].location.left=(int)(((float)region.left)*(((float)width)/((float)target_width)));
    result_boxes[i].location.top=(int)(((float)region.top)*(((float)height)/((float)target_height)));
    result_boxes[i].location.right=(int)(((float)region.right)*(((float)width)/((float)target_width)));
    result_boxes[i].location.bottom=(int)(((float)region.bottom)*(((float)height)/((float)target_height)));
  }
}

bool PDTImpl::inittracking(){
    ocsort::KalmanBoxTracker::count = 0;
    ocsort_tracker = new ocsort::OCSort(
      kExecuteTrackingDetThresh,
      kExecuteTrackingTrackBuffer,
      3,
      kExecuteTrackingIouThresh,
      kExecuteTrackingDeltaT,
      "iou",
      kExecuteTrackingInertia,
      false);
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
    
    Eigen::MatrixXf dets(n_boxes, 5);
    Eigen::Vector2f img_info(width, height);
    Eigen::Vector2f img_size(width, height);
    
    for(int i=0; i<n_boxes; i++){
      #ifdef DUMPBOX
        LOGV("VZ Debug Det Label:[%s], Det Coord:left:[%d],top:[%d],right:[%d],bottom:[%d], score:[%f]", \
          box_info[i].tag.c_str(), box_info[i].location.left, box_info[i].location.top, box_info[i].location.right, box_info[i].location.bottom, box_info[i].score);
        #endif

        dets(i, 0) = box_info[i].location.left;
        dets(i, 1) = box_info[i].location.top;
        dets(i, 2) = box_info[i].location.right;
        dets(i, 3) = box_info[i].location.bottom;
        dets(i, 4) = box_info[i].score;
    }

    auto tracker_start_time = CURRENT_TIME;
    auto tracks = ocsort_tracker->update(dets, img_info, img_size);
    auto tracker_end_time = CURRENT_TIME;
    long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
    g_start_keep_tracking_total_ms += frame_tracker_time_ms;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_starttracking frame="<<m_frame_number
      <<" frame_time_ms="<<frame_tracker_time_ms
      <<" cumulative_total_ms="<<g_start_keep_tracking_total_ms;
    #ifdef DUMPBOX
      LOGV("VZ Debug: #tracks size : [%lu]" , tracks.size());
    #endif

    for (const auto& track : tracks) {
        if (track.size() >= 5) {
            int track_id = static_cast<int>(track(4));
            float tx1 = track(0), ty1 = track(1), tx2 = track(2), ty2 = track(3);

            // Debug log for track ID
            #ifdef DUMPBOX
              LOGV("VZ Debug: Track ID assigned: [%d]", track_id);
            #endif

            float best_dist = std::numeric_limits<float>::max();
            int best_idx = 0;
            for (int j = 0; j < n_boxes; j++) {
              float dx1 = tx1 - box_info[j].location.left;
              float dy1 = ty1 - box_info[j].location.top;
              float dx2 = tx2 - box_info[j].location.right;
              float dy2 = ty2 - box_info[j].location.bottom;
              float dist = dx1*dx1 + dy1*dy1 + dx2*dx2 + dy2*dy2;
              if (dist < best_dist) {
                best_dist = dist;
                best_idx = j;
              }
            }
            float score = box_info[best_idx].score;
            int class_id = box_info[best_idx].tag_id;

            // Debug log for track association
            #ifdef DUMPBOX
              LOGV("VZ Debug: Track ID [%d] associated with class ID [%d], score [%f]", track_id, class_id, score);
            #endif

            // Handle all supported tag categories
            switch(class_id) {
                case 1:  // TAG_OBJECT
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_OBJECT;
                    break;
                case 2:  // TAG_PERSON
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PERSON;
                    break;
                case 3:  // TAG_PETFACE
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PETFACE;
                    break;
                case 5:  // TAG_PET
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PET;
                    break;
                case 6:  // TAG_PET_EYES
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PET_EYES;
                    break;
                default:
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_INVALID;
                    break;
            }

            outroi_info.Box[outroi_info.numOfBoxes].ID = track_id;
            outroi_info.Box[outroi_info.numOfBoxes].score = score;
            outroi_info.Box[outroi_info.numOfBoxes].rect.left = static_cast<int>(track(0));
            outroi_info.Box[outroi_info.numOfBoxes].rect.top = static_cast<int>(track(1));
            outroi_info.Box[outroi_info.numOfBoxes].rect.right = static_cast<int>(track(2));
            outroi_info.Box[outroi_info.numOfBoxes].rect.bottom = static_cast<int>(track(3));

            // Debug log for final track box info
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

            // Update result_boxes with tracked ID
            if (best_idx < result_boxes.size()) {
                result_boxes[best_idx].trackid = track_id;
                #ifdef DUMPBOX
                  LOGV("VZ Debug: Updated result_boxes[%d] with trackid = [%d]", best_idx, track_id);
                #endif
            }

            outroi_info.numOfBoxes++;
        }
    }

    // Debug log for total boxes tracked
    #ifdef DUMPBOX
      LOGV("VZ Debug: Total boxes tracked in this frame: [%d]", outroi_info.numOfBoxes);
    #endif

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
    if(!trackingstarted || trackingstopped)
        return false;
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
    
    Eigen::MatrixXf dets(n_boxes, 5);
    Eigen::Vector2f img_info(m_imgWidth, m_imgheight);
    Eigen::Vector2f img_size(m_imgWidth, m_imgheight);
    
    for(int i=0; i<n_boxes; i++){
        dets(i, 0) = box_info[i].location.left;
        dets(i, 1) = box_info[i].location.top;
        dets(i, 2) = box_info[i].location.right;
        dets(i, 3) = box_info[i].location.bottom;
        dets(i, 4) = box_info[i].score;
    }

    auto tracker_start_time = CURRENT_TIME;
    auto tracks = ocsort_tracker->update(dets, img_info, img_size);
    auto tracker_end_time = CURRENT_TIME;
    long long frame_tracker_time_ms = tracker_end_time - tracker_start_time;
    g_start_keep_tracking_total_ms += frame_tracker_time_ms;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_keeptracking frame="<<m_frame_number
      <<" frame_time_ms="<<frame_tracker_time_ms
      <<" cumulative_total_ms="<<g_start_keep_tracking_total_ms;
    #ifdef DUMPBOX
      LOGV("VZ Debug: #tracks size : [%lu]" , tracks.size());
    #endif

    for (const auto& track : tracks) {
        if (track.size() >= 5) {
            int track_id = static_cast<int>(track(4));
            float tx1 = track(0), ty1 = track(1), tx2 = track(2), ty2 = track(3);

            // Debug log for track ID
            #ifdef DUMPBOX
              LOGV("VZ Debug: Track ID assigned: [%d]", track_id);
            #endif

            float best_dist = std::numeric_limits<float>::max();
            int best_idx = 0;
            for (int j = 0; j < n_boxes; j++) {
              float dx1 = tx1 - box_info[j].location.left;
              float dy1 = ty1 - box_info[j].location.top;
              float dx2 = tx2 - box_info[j].location.right;
              float dy2 = ty2 - box_info[j].location.bottom;
              float dist = dx1*dx1 + dy1*dy1 + dx2*dx2 + dy2*dy2;
              if (dist < best_dist) {
                best_dist = dist;
                best_idx = j;
              }
            }
            float score = box_info[best_idx].score;
            int class_id = box_info[best_idx].tag_id;

            // Debug log for track association
            #ifdef DUMPBOX
              LOGV("VZ Debug: Track ID [%d] associated with class ID [%d], score [%f]", track_id, class_id, score);
            #endif

            // Handle all supported tag categories
            switch(class_id) {
                case 1:  // TAG_OBJECT
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_OBJECT;
                    break;
                case 2:  // TAG_PERSON
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PERSON;
                    break;
                case 3:  // TAG_PETFACE
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PETFACE;
                    break;
                case 5:  // TAG_PET
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PET;
                    break;
                case 6:  // TAG_PET_EYES
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_PET_EYES;
                    break;
                default:
                    outroi_info.Box[outroi_info.numOfBoxes].tag_class = vizpet::PetDetector::TagCategory::TAG_INVALID;
                    break;
            }

            outroi_info.Box[outroi_info.numOfBoxes].ID = track_id;
            outroi_info.Box[outroi_info.numOfBoxes].score = score;
            outroi_info.Box[outroi_info.numOfBoxes].rect.left = static_cast<int>(track(0));
            outroi_info.Box[outroi_info.numOfBoxes].rect.top = static_cast<int>(track(1));
            outroi_info.Box[outroi_info.numOfBoxes].rect.right = static_cast<int>(track(2));
            outroi_info.Box[outroi_info.numOfBoxes].rect.bottom = static_cast<int>(track(3));

            // Debug log for final track box info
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

            // Update result_boxes with tracked ID
            if (best_idx < result_boxes.size()) {
                result_boxes[best_idx].trackid = track_id;
                #ifdef DUMPBOX
                  LOGV("VZ Debug: Updated result_boxes[%d] with trackid = [%d]", best_idx, track_id);
                #endif
            }

            outroi_info.numOfBoxes++;
        }
    }

    // Debug log for total boxes tracked
    #ifdef DUMPBOX
      LOGV("VZ Debug: Total boxes tracked in this frame: [%d]", outroi_info.numOfBoxes);
    #endif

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
    return;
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
      // Optional: Also shrink to fit if you want to release memory immediately
      movingAvgVec.shrink_to_fit();
    #endif
    m_frame_number = 0;
    LG<<"VZ Debug: OCSORT_TRACKER_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_exec_with_tracking_total_ms;
    g_exec_with_tracking_total_ms = 0;
    LG<<"VZ Debug: DETECTOR_TIME execute_with_tracking VIDEO_TOTAL_ms="<<g_detector_ewt_total_ms;
    g_detector_ewt_total_ms = 0;
    return;
}


