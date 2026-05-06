#include "KalmanBoxTracker.hpp"
#include "Utilities.hpp"
#include <cmath>

namespace {

const Eigen::MatrixXf& default_transition_matrix() {
    static const Eigen::MatrixXf matrix = [] {
        Eigen::MatrixXf F(7, 7);
        F << 1, 0, 0, 0, 1, 0, 0,
             0, 1, 0, 0, 0, 1, 0,
             0, 0, 1, 0, 0, 0, 1,
             0, 0, 0, 1, 0, 0, 0,
             0, 0, 0, 0, 1, 0, 0,
             0, 0, 0, 0, 0, 1, 0,
             0, 0, 0, 0, 0, 0, 1;
        return F;
    }();
    return matrix;
}

const Eigen::MatrixXf& default_measurement_matrix() {
    static const Eigen::MatrixXf matrix = [] {
        Eigen::MatrixXf H(4, 7);
        H << 1, 0, 0, 0, 0, 0, 0,
             0, 1, 0, 0, 0, 0, 0,
             0, 0, 1, 0, 0, 0, 0,
             0, 0, 0, 1, 0, 0, 0;
        return H;
    }();
    return matrix;
}

const Eigen::MatrixXf& default_measurement_noise() {
    static const Eigen::MatrixXf matrix = [] {
        Eigen::MatrixXf R = Eigen::MatrixXf::Identity(4, 4);
        R(2, 2) *= 10.0f;
        R(3, 3) *= 10.0f;
        return R;
    }();
    return matrix;
}

const Eigen::MatrixXf& default_process_noise() {
    static const Eigen::MatrixXf matrix = [] {
        Eigen::MatrixXf Q = Eigen::MatrixXf::Identity(7, 7);
        Q(6, 6) *= 0.01f;
        for (int i = 4; i < 7; ++i) {
            Q(i, i) *= 0.01f;
        }
        return Q;
    }();
    return matrix;
}

const Eigen::MatrixXf& default_covariance() {
    static const Eigen::MatrixXf matrix = [] {
        Eigen::MatrixXf P = Eigen::MatrixXf::Identity(7, 7);
        for (int i = 4; i < 7; ++i) {
            P(i, i) *= 1000.0f;
        }
        P *= 10.0f;
        return P;
    }();
    return matrix;
}

} // namespace

namespace ocsort {

int KalmanBoxTracker::count = 0;

KalmanBoxTracker::KalmanBoxTracker(const Eigen::VectorXf& bbox, int delta_t_)
    : delta_t(delta_t_), kf(7, 4) {
    // Initialize Kalman Filter with constant velocity model
    kf.set_F(default_transition_matrix());
    kf.set_H(default_measurement_matrix());
    kf.set_R(default_measurement_noise());
    kf.set_Q(default_process_noise());
    kf.set_covariance(default_covariance());
    
    // Initialize state directly from the first observation, matching SORT/OC-SORT.
    Eigen::VectorXf x = Eigen::VectorXf::Zero(7);
    x.head(4) = convert_bbox_to_z(bbox.head(4));
    kf.set_state(x);
    
    // Initialize tracker state
    id = KalmanBoxTracker::count;
    KalmanBoxTracker::count++;
    
    time_since_update = 0;
    hits = 0;
    hit_streak = 0;
    age = 0;
    
    last_observation = Eigen::RowVectorXf::Zero(5);
    last_observation.head(5) = bbox;
    
    observations[age] = last_observation;
    history_observations.push_back(last_observation);
    
    velocity = Eigen::Vector2f::Zero();
}

void KalmanBoxTracker::update(const Eigen::VectorXf* bbox) {
    if (bbox) {
        // Estimate velocity if we have previous observation
        if (last_observation.sum() >= 0) {
            Eigen::RowVectorXf previous_box;
            bool found = false;
            
            for (int i = 0; i < delta_t; ++i) {
                int dt = delta_t - i;
                auto it = observations.find(age - dt);
                if (it != observations.end()) {
                    previous_box = it->second;
                    found = true;
                    break;
                }
            }
            
            if (!found) {
                previous_box = last_observation;
            }
            
            // Estimate speed direction with observations delta_t steps away
            velocity = speed_direction(previous_box, *bbox);
        }
        
        // Insert new observation
        last_observation = *bbox;
        observations[age] = last_observation;
        history_observations.push_back(last_observation);
        
        time_since_update = 0;
        history.clear();
        hits++;
        hit_streak++;
        
        // Update Kalman filter
        Eigen::VectorXf z = convert_bbox_to_z(bbox->head(4));
        kf.update(&z);
    } else {
        kf.update(nullptr);
    }
}

Eigen::VectorXf KalmanBoxTracker::predict() {
    // Prevent area from going negative: zero out area velocity if predicted area would be <= 0
    const Eigen::VectorXf& state = kf.get_state();
    if ((state(6) + state(2)) <= 0) {
        Eigen::VectorXf x_fixed = state;
        x_fixed(6) *= 0.0f;
        kf.set_state(x_fixed);
    }
    
    kf.predict();
    age++;
    
    if (time_since_update > 0) {
        hit_streak = 0;
    }
    time_since_update++;
    
    Eigen::VectorXf bbox = convert_x_to_bbox(kf.get_state().head(4));
    history.push_back(bbox);
    
    return bbox;
}

Eigen::VectorXf KalmanBoxTracker::get_state() {
    return convert_x_to_bbox(kf.get_state().head(4));
}

} // namespace ocsort
