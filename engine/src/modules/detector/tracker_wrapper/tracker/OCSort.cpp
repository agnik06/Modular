#include "OCSort.hpp"
#include "Utilities.hpp"
#include "Association.hpp"
#include <algorithm>
#include <chrono>
#include "logger/logger.hpp"

#define TIME_IN_MILLISECONDS(x) (std::chrono::duration_cast<std::chrono::milliseconds>(x).count())

namespace ocsort {

OCSort::OCSort(float det_thresh_, int max_age_, int min_hits_, 
                float iou_threshold_, int delta_t_, std::string asso_func_, 
                float inertia_, bool use_byte_)
    : max_age(max_age_), min_hits(min_hits_), iou_threshold(iou_threshold_),
      det_thresh(det_thresh_), delta_t(delta_t_), inertia(inertia_), 
      use_byte(use_byte_) {
    
    trackers.clear();
    frame_count = 0;

    if (asso_func_ == "giou") {
        asso_func = giou_batch;
    } else if (asso_func_ == "diou") {
        asso_func = diou_batch;
    } else if (asso_func_ == "ciou") {
        asso_func = ciou_batch;
    } else if (asso_func_ == "ct_dist") {
        asso_func = ct_dist;
    } else {
        asso_func = iou_batch;
    }
}

std::vector<Eigen::RowVectorXf> OCSort::update(const Eigen::MatrixXf& output_results,
                                                 const Eigen::Vector2f& img_info,
                                                 const Eigen::Vector2f& img_size) {
    frame_count++;

    Eigen::MatrixXf dets_first(0, 5);
    Eigen::MatrixXf dets_second(0, 5);

    const int det_count = output_results.rows();
    if (det_count > 0) {
        float img_h = img_info(0);
        float img_w = img_info(1);
        float scale = std::min(img_size(0) / img_h, img_size(1) / img_w);
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 1.0f;

        dets_first.resize(det_count, 5);
        dets_second.resize(det_count, 5);

        int first_idx = 0;
        int second_idx = 0;
        for (int i = 0; i < det_count; ++i) {
            const float score = output_results(i, 4);
            Eigen::MatrixXf* target = nullptr;
            int target_row = 0;

            if (score > 0.1f && score < det_thresh) {
                target = &dets_second;
                target_row = second_idx++;
            } else if (score >= det_thresh) {
                target = &dets_first;
                target_row = first_idx++;
            }

            if (target) {
                (*target)(target_row, 0) = output_results(i, 0) * inv_scale;
                (*target)(target_row, 1) = output_results(i, 1) * inv_scale;
                (*target)(target_row, 2) = output_results(i, 2) * inv_scale;
                (*target)(target_row, 3) = output_results(i, 3) * inv_scale;
                (*target)(target_row, 4) = score;
            }
        }

        dets_first.conservativeResize(first_idx, Eigen::NoChange);
        dets_second.conservativeResize(second_idx, Eigen::NoChange);
    }

    std::vector<int> to_del;
    to_del.reserve(trackers.size());

    for (size_t i = 0; i < trackers.size(); ++i) {
        Eigen::VectorXf pos = trackers[i].predict();

        if (pos.array().isNaN().any()) {
            to_del.push_back(i);
        }
    }
    
    // Remove invalid trackers
    for (auto it = to_del.rbegin(); it != to_del.rend(); ++it) {
        trackers.erase(trackers.begin() + *it);
    }

    const int n_trk = static_cast<int>(trackers.size());
    cached_trks_.resize(n_trk, 5);
    cached_velocities_.resize(n_trk, 2);
    cached_last_boxes_.resize(n_trk, 5);
    cached_k_observations_.resize(n_trk, 5);

    Eigen::MatrixXf& trks = cached_trks_;
    Eigen::MatrixXf& velocities = cached_velocities_;
    Eigen::MatrixXf& last_boxes = cached_last_boxes_;
    Eigen::MatrixXf& k_observations = cached_k_observations_;

    for (size_t i = 0; i < trackers.size(); ++i) {
        Eigen::Vector4f state = trackers[i].get_state();
        trks(i, 0) = state(0);
        trks(i, 1) = state(1);
        trks(i, 2) = state(2);
        trks(i, 3) = state(3);
        trks(i, 4) = 0.0f;
    }

    for (size_t i = 0; i < trackers.size(); ++i) {
        velocities(i, 0) = trackers[i].velocity(0);
        velocities(i, 1) = trackers[i].velocity(1);
        for (int j = 0; j < 5; ++j) {
            last_boxes(i, j) = trackers[i].last_observation(j);
        }
        Eigen::VectorXf k_obs = k_previous_obs(trackers[i].observations, 
                                               trackers[i].age, delta_t);
        for (int j = 0; j < 5; ++j) {
            k_observations(i, j) = k_obs(j);
        }
    }

    std::vector<std::vector<int>> matched;
    std::vector<int> unmatched_dets;
    std::vector<int> unmatched_trks;

    std::tie(matched, unmatched_dets, unmatched_trks) = associate(
        dets_first, trks, iou_threshold, velocities, k_observations, inertia);

    for (const auto& m : matched) {
        Eigen::VectorXf tmp_bbox = dets_first.row(m[0]).transpose();
        trackers[m[1]].update(&tmp_bbox);
    }

    if (use_byte && dets_second.rows() > 0 && !unmatched_trks.empty()) {
        Eigen::MatrixXf u_trks(unmatched_trks.size(), trks.cols());
        for (size_t i = 0; i < unmatched_trks.size(); ++i) {
            u_trks.row(i) = trks.row(unmatched_trks[i]);
        }
        
        Eigen::MatrixXf iou_left = asso_func(dets_second, u_trks);
        
        if (iou_left.rows() > 0 && iou_left.cols() > 0 &&
            iou_left.maxCoeff() > iou_threshold) {
            Eigen::MatrixXf cost_matrix = -iou_left;
            std::vector<std::vector<int>> matched_indices = linear_assignment(cost_matrix);
            
            std::vector<int> to_remove_trk_indices;
            for (const auto& m : matched_indices) {
                int det_ind = m[0];
                int trk_ind = unmatched_trks[m[1]];
                
                if (iou_left(m[0], m[1]) < iou_threshold) continue;
                
                Eigen::VectorXf tmp_bbox = dets_second.row(det_ind).transpose();
                trackers[trk_ind].update(&tmp_bbox);
                to_remove_trk_indices.push_back(trk_ind);
            }
            
            std::sort(to_remove_trk_indices.begin(), to_remove_trk_indices.end());
            std::sort(unmatched_trks.begin(), unmatched_trks.end());
            
            std::vector<int> tmp_res(unmatched_trks.size());
            auto end_it = std::set_difference(unmatched_trks.begin(), unmatched_trks.end(),
                                              to_remove_trk_indices.begin(), to_remove_trk_indices.end(),
                                              tmp_res.begin());
            tmp_res.resize(end_it - tmp_res.begin());
            unmatched_trks = tmp_res;
        }
    }

    if (!unmatched_dets.empty() && !unmatched_trks.empty()) {
        Eigen::MatrixXf left_dets(unmatched_dets.size(), 5);
        for (size_t i = 0; i < unmatched_dets.size(); ++i) {
            left_dets.row(i) = dets_first.row(unmatched_dets[i]);
        }
        
        Eigen::MatrixXf left_trks(unmatched_trks.size(), last_boxes.cols());
        for (size_t i = 0; i < unmatched_trks.size(); ++i) {
            left_trks.row(i) = last_boxes.row(unmatched_trks[i]);
        }
        
        Eigen::MatrixXf iou_left = asso_func(left_dets, left_trks);
        
        if (iou_left.rows() > 0 && iou_left.cols() > 0 &&
            iou_left.maxCoeff() > iou_threshold) {
            Eigen::MatrixXf cost_matrix = -iou_left;
            std::vector<std::vector<int>> rematched_indices = linear_assignment(cost_matrix);
            
            std::vector<int> to_remove_det_indices;
            std::vector<int> to_remove_trk_indices;
            
            for (const auto& m : rematched_indices) {
                int det_ind = unmatched_dets[m[0]];
                int trk_ind = unmatched_trks[m[1]];
                
                if (iou_left(m[0], m[1]) < iou_threshold) continue;
                
                Eigen::VectorXf tmp_bbox = dets_first.row(det_ind).transpose();
                trackers[trk_ind].update(&tmp_bbox);
                to_remove_det_indices.push_back(det_ind);
                to_remove_trk_indices.push_back(trk_ind);
            }
            
            std::sort(to_remove_det_indices.begin(), to_remove_det_indices.end());
            std::sort(unmatched_dets.begin(), unmatched_dets.end());
            
            std::vector<int> tmp_res(unmatched_dets.size());
            auto end_it = std::set_difference(unmatched_dets.begin(), unmatched_dets.end(),
                                              to_remove_det_indices.begin(), to_remove_det_indices.end(),
                                              tmp_res.begin());
            tmp_res.resize(end_it - tmp_res.begin());
            unmatched_dets = tmp_res;
            
            std::sort(to_remove_trk_indices.begin(), to_remove_trk_indices.end());
            std::sort(unmatched_trks.begin(), unmatched_trks.end());
            
            tmp_res.clear();
            tmp_res.resize(unmatched_trks.size());
            end_it = std::set_difference(unmatched_trks.begin(), unmatched_trks.end(),
                                        to_remove_trk_indices.begin(), to_remove_trk_indices.end(),
                                        tmp_res.begin());
            tmp_res.resize(end_it - tmp_res.begin());
            unmatched_trks = tmp_res;
        }
    }

    for (int m : unmatched_trks) {
        trackers[m].update(nullptr);
    }

    if (!unmatched_dets.empty()) {
        trackers.reserve(trackers.size() + unmatched_dets.size());
    }
    for (int i : unmatched_dets) {
        Eigen::VectorXf tmp_bbox = dets_first.row(i).transpose();
        KalmanBoxTracker trk(tmp_bbox, delta_t);
        trackers.push_back(trk);
    }

    std::vector<Eigen::RowVectorXf> ret;
    ret.reserve(trackers.size());
    for (int i = static_cast<int>(trackers.size()) - 1; i >= 0; --i) {
        Eigen::Vector4f d;
        
        if (trackers[i].last_observation.sum() < 0) {
            d = trackers[i].get_state();
        } else {
            d = trackers[i].last_observation.head(4);
        }
        
        if (trackers[i].time_since_update < 1 &&
        (trackers[i].hit_streak>=min_hits || frame_count<=min_hits)) {
            Eigen::RowVectorXf tracking_res(5);
            tracking_res << d(0), d(1), d(2), d(3), trackers[i].id + 1;
            ret.push_back(tracking_res);
        }
        
        // Remove dead tracklet
        if (trackers[i].time_since_update > max_age) {
            trackers.erase(trackers.begin() + i);
        }
    }
    
    return ret;
}

std::vector<Eigen::RowVectorXf> OCSort::update_public(const Eigen::MatrixXf& dets,
                                                        const Eigen::VectorXi& cates,
                                                        const Eigen::VectorXf& scores) {
    frame_count++;
    
    // Timing variables
    auto frame_start_time = std::chrono::steady_clock::now();
    auto phase_start_time = frame_start_time;
    long long total_tracker_time_ms = 0;
    long long phase_time_ms = 0;
    
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Starting tracker update_public";
    
    // Phase 1: Filter detections by threshold
    phase_start_time = std::chrono::steady_clock::now();
    std::vector<int> remain_inds_vec;
    for (int i = 0; i < scores.rows(); ++i) {
        if (scores(i) > det_thresh) {
            remain_inds_vec.push_back(i);
        }
    }
    
    Eigen::MatrixXf filtered_dets(remain_inds_vec.size(), dets.cols());
    Eigen::VectorXi filtered_cates(remain_inds_vec.size());
    
    for (size_t i = 0; i < remain_inds_vec.size(); ++i) {
        int idx = remain_inds_vec[i];
        filtered_dets.row(i) = dets.row(idx);
        filtered_cates(i) = cates(idx);
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 1 (Filter detections): " << phase_time_ms << " ms";
    
    // Phase 2: Collect predictions and identify invalid trackers
    phase_start_time = std::chrono::steady_clock::now();
    std::vector<int> to_del;
    
    for (size_t i = 0; i < trackers.size(); ++i) {
        Eigen::VectorXf pos = trackers[i].predict();
        
        if (pos.array().isNaN().any()) {
            to_del.push_back(i);
        }
    }
    
    // Remove invalid trackers
    for (auto it = to_del.rbegin(); it != to_del.rend(); ++it) {
        trackers.erase(trackers.begin() + *it);
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 2 (Predictions): " << phase_time_ms << " ms";
    
    // Phase 3: Get predicted locations from existing trackers
    phase_start_time = std::chrono::steady_clock::now();
    const int n_trk = static_cast<int>(trackers.size());
    cached_trks_.resize(n_trk, 5);
    Eigen::MatrixXf& trks = cached_trks_;
    for (size_t i = 0; i < trackers.size(); ++i) {
        Eigen::Vector4f state = trackers[i].get_state();
        trks(i, 0) = state(0);
        trks(i, 1) = state(1);
        trks(i, 2) = state(2);
        trks(i, 3) = state(3);
        trks(i, 4) = 0.0f;
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 3 (Get predictions): " << phase_time_ms << " ms";
    
    // Phase 4: Collect velocities and observations
    phase_start_time = std::chrono::steady_clock::now();
    cached_velocities_.resize(n_trk, 2);
    cached_last_boxes_.resize(n_trk, 5);
    cached_k_observations_.resize(n_trk, 5);
    Eigen::MatrixXf& velocities = cached_velocities_;
    Eigen::MatrixXf& last_boxes = cached_last_boxes_;
    Eigen::MatrixXf& k_observations = cached_k_observations_;
    
    for (size_t i = 0; i < trackers.size(); ++i) {
        velocities(i, 0) = trackers[i].velocity(0);
        velocities(i, 1) = trackers[i].velocity(1);
        for (int j = 0; j < 5; ++j) {
            last_boxes(i, j) = trackers[i].last_observation(j);
        }
        Eigen::VectorXf k_obs = k_previous_obs(trackers[i].observations, 
                                               trackers[i].age, delta_t);
        for (int j = 0; j < 5; ++j) {
            k_observations(i, j) = k_obs(j);
        }
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 4 (Collect data): " << phase_time_ms << " ms";
    
    // Phase 5: First round of association
    phase_start_time = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> matched;
    std::vector<int> unmatched_dets;
    std::vector<int> unmatched_trks;
    
    std::tie(matched, unmatched_dets, unmatched_trks) = associate_kitti(
        filtered_dets, trks, filtered_cates, iou_threshold, 
        velocities, k_observations, inertia);
    
    for (const auto& m : matched) {
        Eigen::VectorXf tmp_bbox = filtered_dets.row(m[0]).transpose();
        trackers[m[1]].update(&tmp_bbox);
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 5 (First association): " << phase_time_ms << " ms";
    
    // Phase 6: Re-association for remaining unmatched
    phase_start_time = std::chrono::steady_clock::now();
    if (!unmatched_dets.empty() && !unmatched_trks.empty()) {
        Eigen::MatrixXf left_dets(unmatched_dets.size(), filtered_dets.cols());
        for (size_t i = 0; i < unmatched_dets.size(); ++i) {
            left_dets.row(i) = filtered_dets.row(unmatched_dets[i]);
        }
        
        Eigen::MatrixXf left_trks(unmatched_trks.size(), last_boxes.cols());
        for (size_t i = 0; i < unmatched_trks.size(); ++i) {
            left_trks.row(i) = last_boxes.row(unmatched_trks[i]);
        }
        
        Eigen::MatrixXf iou_left = asso_func(left_dets, left_trks);
        
        // Category mismatch cost
        Eigen::MatrixXf cate_matrix = Eigen::MatrixXf::Zero(unmatched_dets.size(), unmatched_trks.size());
        for (size_t i = 0; i < unmatched_dets.size(); ++i) {
            for (size_t j = 0; j < unmatched_trks.size(); ++j) {
                if (filtered_cates(unmatched_dets[i]) != trks(unmatched_trks[j], 4)) {
                    cate_matrix(i, j) = -1e6f;
                }
            }
        }
        
        Eigen::MatrixXf cost_matrix = -iou_left - cate_matrix;
        
        if (iou_left.maxCoeff() > iou_threshold - 0.1f) {
            std::vector<std::vector<int>> rematched_indices = linear_assignment(cost_matrix);
            
            std::vector<int> to_remove_det_indices;
            std::vector<int> to_remove_trk_indices;
            
            for (const auto& m : rematched_indices) {
                int det_ind = unmatched_dets[m[0]];
                int trk_ind = unmatched_trks[m[1]];
                
                if (iou_left(m[0], m[1]) < iou_threshold - 0.1f) continue;
                
                Eigen::VectorXf tmp_bbox = filtered_dets.row(det_ind).transpose();
                trackers[trk_ind].update(&tmp_bbox);
                to_remove_det_indices.push_back(det_ind);
                to_remove_trk_indices.push_back(trk_ind);
            }
            
            std::sort(to_remove_det_indices.begin(), to_remove_det_indices.end());
            std::sort(unmatched_dets.begin(), unmatched_dets.end());
            
            std::vector<int> tmp_res(unmatched_dets.size());
            auto end_it = std::set_difference(unmatched_dets.begin(), unmatched_dets.end(),
                                              to_remove_det_indices.begin(), to_remove_det_indices.end(),
                                              tmp_res.begin());
            tmp_res.resize(end_it - tmp_res.begin());
            unmatched_dets = tmp_res;
            
            std::sort(to_remove_trk_indices.begin(), to_remove_trk_indices.end());
            std::sort(unmatched_trks.begin(), unmatched_trks.end());
            
            tmp_res.clear();
            tmp_res.resize(unmatched_trks.size());
            end_it = std::set_difference(unmatched_trks.begin(), unmatched_trks.end(),
                                        to_remove_trk_indices.begin(), to_remove_trk_indices.end(),
                                        tmp_res.begin());
            tmp_res.resize(end_it - tmp_res.begin());
            unmatched_trks = tmp_res;
        }
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 6 (Re-association): " << phase_time_ms << " ms";
    
    // Phase 7: Create new trackers for unmatched detections
    phase_start_time = std::chrono::steady_clock::now();
    if (!unmatched_dets.empty()) {
        trackers.reserve(trackers.size() + unmatched_dets.size());
    }
    for (int i : unmatched_dets) {
        Eigen::VectorXf tmp_bbox = filtered_dets.row(i).transpose();
        KalmanBoxTracker trk(tmp_bbox, delta_t);
        trackers.push_back(trk);
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 7 (Create new trackers): " << phase_time_ms << " ms";
    
    // Phase 8: Collect results
    phase_start_time = std::chrono::steady_clock::now();
    std::vector<Eigen::RowVectorXf> ret;
    ret.reserve(trackers.size());
    for (int i = static_cast<int>(trackers.size()) - 1; i >= 0; --i) {
        Eigen::Vector4f d;
        
        if (trackers[i].last_observation.sum() > 0) {
            d = trackers[i].last_observation.head(4);
        } else {
            d = trackers[i].get_state();
        }
        
        if (trackers[i].time_since_update < 1) {
            if (frame_count <= min_hits || trackers[i].hit_streak >= min_hits) {
                Eigen::RowVectorXf tracking_res(7);
                tracking_res << d(0), d(1), d(2), d(3), trackers[i].id + 1, 
                                 0.0f, 0.0f;  // Category and time offset
                ret.push_back(tracking_res);
            }
        }
        
        // Remove dead tracklet
        if (trackers[i].time_since_update > max_age) {
            trackers.erase(trackers.begin() + i);
        }
    }
    phase_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - phase_start_time);
    total_tracker_time_ms += phase_time_ms;
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - Phase 8 (Collect results): " << phase_time_ms << " ms";
    
    long long frame_total_time_ms = TIME_IN_MILLISECONDS(std::chrono::steady_clock::now() - frame_start_time);
    LG << "OCSORT_DEBUG: Frame " << frame_count << " - TOTAL TRACKER TIME (update_public): " << total_tracker_time_ms << " ms (Measured), " << frame_total_time_ms << " ms (Actual)";
    
    return ret;
}

} // namespace ocsort
