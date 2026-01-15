#include "mobile_aloha_teleop.hpp"

#include "orientation_tools.hpp"

#include <array>
#include <iostream>

using namespace std;
using namespace mobile_aloha;

namespace pin = pinocchio;
namespace ik = ik_geo;
namespace ori = orientation_tools;

MobileAlohaTeleop::MobileAlohaTeleop(const double Hz)
  : Node("mobile_aloha_teleop"),
    loop_rate_(Hz),
    q_wxai_left_(Vec8<double>::Zero()),
    q_wxai_right_(Vec8<double>::Zero()),
    q_wxai_left_des_(Vec8<double>::Zero()),
    q_wxai_right_des_(Vec8<double>::Zero()),
    quat_wxai_left_(Eigen::Quaternion<double>::Identity()),
    quat_wxai_right_(Eigen::Quaternion<double>::Identity())
{
  // q_wxai_left_ << 0.0, 0.5, 0.8, -0.4, 0.0, 0.0, 0.04, 0.04;
  // q_wxai_right_ << 0.0, 0.5, 0.8, -0.4, 0.0, 0.0, 0.04, 0.04;
  q_wxai_left_ << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.044, 0.044;
  q_wxai_right_ << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.044, 0.044;
  // * IK-GEO
  // wxai_left_ = std::make_unique<ik::Robot>(ik::Robot::three_parallel_two_intersecting(h, p));
  // wxai_right_ = std::make_unique<ik::Robot>(ik::Robot::three_parallel_two_intersecting(h, p));

  // * Build bimanual WXAI model from URDF
  std::string root_path = PROJECT_ROOT_DIR;
  urdf_filename_ = root_path + "/assets/model/urdf/wxai_base.urdf";

  try
  {
    pin::urdf::buildModel(urdf_filename_, wxai_left_model_);
    wxai_left_data_ = pin::Data(wxai_left_model_);
    wxai_left_ee_frame_id_ = wxai_left_model_.getFrameId("ee_gripper_link");

    pin::urdf::buildModel(urdf_filename_, wxai_right_model_);
    wxai_right_data_ = pin::Data(wxai_right_model_);
    wxai_right_ee_frame_id_ = wxai_right_model_.getFrameId("ee_gripper_link");

    // update initial pose using FK
    pin::forwardKinematics(wxai_left_model_, wxai_left_data_, q_wxai_left_);
    pin::updateFramePlacements(wxai_left_model_, wxai_left_data_);
    p_wxai_left_ = wxai_left_data_.oMf[wxai_left_ee_frame_id_].translation();
    R_wxai_left_ = wxai_left_data_.oMf[wxai_left_ee_frame_id_].rotation();
    p_wxai_left_des_ = p_wxai_left_;  // Initialize desired pose with current pose
    R_wxai_left_des_ = R_wxai_left_;
    quat_wxai_left_ = Eigen::Quaterniond(R_wxai_left_);
    q_wxai_left_des_ = q_wxai_left_;  // Initialize desired config with current config

    pin::forwardKinematics(wxai_right_model_, wxai_right_data_, q_wxai_right_);
    pin::updateFramePlacements(wxai_right_model_, wxai_right_data_);
    p_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].translation();
    R_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].rotation();
    p_wxai_right_des_ = p_wxai_right_;  // Initialize desired pose with current pose
    R_wxai_right_des_ = R_wxai_right_;
    quat_wxai_right_ = Eigen::Quaterniond(R_wxai_right_);
    q_wxai_right_des_ = q_wxai_right_;  // Initialize desired config with current config

    RCLCPP_INFO(this->get_logger(), "Initial left arm position: [%.3f, %.3f, %.3f]",
                p_wxai_left_(0), p_wxai_left_(1), p_wxai_left_(2));
    RCLCPP_INFO(this->get_logger(), "Initial right arm position: [%.3f, %.3f, %.3f]",
                p_wxai_right_(0), p_wxai_right_(1), p_wxai_right_(2));
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(this->get_logger(), "Failed to build model from URDF: %s", e.what());
    return;
  }

  // * Define Subscriber
  sub_joy_ = this->create_subscription<sensor_msgs::msg::Joy>(
    "joy", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
    std::bind(&MobileAlohaTeleop::sub_joy_command, this, std::placeholders::_1));

  sub_base_cmd_ = this->create_subscription<geometry_msgs::msg::Twist>(
    "key_vel", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
    std::bind(&MobileAlohaTeleop::sub_base_command, this, std::placeholders::_1));

  const auto qos_obs = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  sub_observation_ = this->create_subscription<sensor_msgs::msg::JointState>(
    "mobile_aloha/observation", qos_obs,
    std::bind(&MobileAlohaTeleop::subscribe_observation, this, std::placeholders::_1));

  // * Define Publisher
  const auto qos_action = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  pub_action_ =
    this->create_publisher<sensor_msgs::msg::JointState>("mobile_aloha/action", qos_action);
  msg_action_.name.resize(kActionDim);
  msg_action_.position.resize(kActionDim);
  msg_action_.velocity.resize(kActionDim);
  msg_action_.effort.resize(kActionDim);
  // timer_ = this->create_wall_timer(2ms, std::bind(&MobileAlohaTeleop::publish_action, this));

  RCLCPP_INFO(this->get_logger(), "MobileAlohaTeleop initialized");
}

void MobileAlohaTeleop::update()
{
  rclcpp::Time prev_time = this->now();

  while (rclcpp::ok())
  {
    rclcpp::spin_some(this->shared_from_this());

    rclcpp::Time current_time = this->now();
    double dt = (current_time - prev_time).seconds();
    loop_time_ += dt;
    prev_time = current_time;

    // Skip IK calculation until first observation is received
    if (!observation_received_)
    {
      loop_rate_.sleep();
      continue;
    }

    // * Apply exponential smoothing to base command (low-pass filter)
    // v_new = alpha * v_raw + (1 - alpha) * v_old
    v_base_des_ = base_cmd_alpha_ * v_base_cmd_raw_ + (1.0 - base_cmd_alpha_) * v_base_des_;

    // * Check if there's any joystick command
    Vec3<double> v_wxai_left_des = V_wxai_left_des_.head(3);
    Vec3<double> w_wxai_left_des = V_wxai_left_des_.tail(3);
    Vec3<double> v_wxai_right_des = V_wxai_right_des_.head(3);
    Vec3<double> w_wxai_right_des = V_wxai_right_des_.tail(3);

    // * Update desired pose by joystick command (integrate twist on top of current observed pose)
    p_wxai_left_des_ += v_wxai_left_des * dt;
    quat_wxai_left_ = ori::get_new_quaternion(quat_wxai_left_, w_wxai_left_des, dt);
    R_wxai_left_des_ = ori::quaternion_to_rotation(quat_wxai_left_);

    p_wxai_right_des_ += v_wxai_right_des * dt;
    quat_wxai_right_ = ori::get_new_quaternion(quat_wxai_right_, w_wxai_right_des, dt);
    R_wxai_right_des_ = ori::quaternion_to_rotation(quat_wxai_right_);

    // Debug: Print twist and target pose
    // static int twist_counter = 0;
    // if (twist_counter++ % 100 == 0)
    // {
    //   RCLCPP_INFO(this->get_logger(),
    //               "Twist: v=[%.3f,%.3f,%.3f] w=[%.3f,%.3f,%.3f] -> p_target=[%.3f,%.3f,%.3f]",
    //               v_wxai_left_des(0), v_wxai_left_des(1), v_wxai_left_des(2), w_wxai_left_des(0),
    //               w_wxai_left_des(1), w_wxai_left_des(2), p_wxai_left_des_(0),
    //               p_wxai_left_des_(1), p_wxai_left_des_(2));
    // }

    // * Solve IK for left arm using Jacobian method (Damped Least-Squares)
    // Compute Jacobian using Pinocchio
    pin::computeJointJacobians(wxai_left_model_, wxai_left_data_, q_wxai_left_);
    pin::Data::Matrix6x J_left = pin::Data::Matrix6x::Zero(6, wxai_left_model_.nv);
    pin::getFrameJacobian(wxai_left_model_, wxai_left_data_, wxai_left_ee_frame_id_,
                          pin::LOCAL_WORLD_ALIGNED, J_left);

    // Only use first 6 joints (ignore gripper joints)
    Eigen::Matrix<double, 6, 6> J_left_6dof = J_left.block<6, 6>(0, 0);

    // Position error (3D)
    Vec3<double> pos_error = p_wxai_left_des_ - p_wxai_left_;

    // Orientation error (axis-angle approximation from quaternions)
    Eigen::Quaterniond q_current(R_wxai_left_);
    Eigen::Quaterniond q_desired(R_wxai_left_des_);
    Eigen::Quaterniond q_error = q_desired * q_current.conjugate();
    Vec3<double> ori_error = q_error.vec() * std::copysign(1.0, q_error.w());

    // Combined 6D error
    Vec6<double> error;
    error << pos_error, ori_error;

    // Damped Least-Squares pseudo-inverse
    const double ik_damping = 0.05;  // Reduced damping for smoother motion
    const double ik_scale = 1.0;     // Increased scale for faster response
    Eigen::Matrix<double, 6, 6> damping_matrix =
      Eigen::Matrix<double, 6, 6>::Identity() * (ik_damping * ik_damping);

    Eigen::Matrix<double, 6, 6> JJT = J_left_6dof * J_left_6dof.transpose() + damping_matrix;
    Vec6<double> delta_q_left = ik_scale * J_left_6dof.transpose() * JJT.inverse() * error;

    // Update joint positions
    for (int i = 0; i < 6; ++i)
    {
      q_wxai_left_des_(i) = q_wxai_left_(i) + delta_q_left(i);
    }

    // * OLD: Geometric IK using ik-geo library (commented out)
    // double p_left_des[3];
    // for (int i = 0; i < 3; ++i)
    //   p_left_des[i] = p_wxai_left_des_(i);

    // double R_left_des[9];
    // for (int i = 0; i < 3; ++i)
    //   for (int j = 0; j < 3; ++j)
    //     R_left_des[i * 3 + j] = R_wxai_left_des_(i, j);

    // std::vector<ik::Solution> solutions_left;
    // ik::Robot wxai_left = ik::Robot::three_parallel_two_intersecting(h_, p_);
    // wxai_left.ik(R_left_des, p_left_des, solutions_left);

    // if (!solutions_left.empty())
    // {
    //   // Step 1: Filter feasible solutions by verifying with FK
    //   std::vector<int> feasible_indices;
    //   const double pos_tolerance = 0.01;  // 10mm position tolerance
    //   // const double rot_tolerance = 0.05;   // rotation tolerance (Frobenius norm)
    //
    //   static int verify_counter = 0;
    //   bool print_debug = (verify_counter++ % 100 == 0);
    //
    //   for (size_t idx = 0; idx < solutions_left.size(); ++idx)
    //   {
    //     auto & sol = solutions_left[idx];
    //
    //     // Verify IK solution with FK
    //     std::array<double, 9> R_verify;
    //     std::array<double, 3> p_verify;
    //     wxai_left.fk(sol.q, R_verify, p_verify);
    //
    //     // Calculate position error
    //     double pos_error = std::sqrt(std::pow(p_verify[0] - p_left_des[0], 2) +
    //                                  std::pow(p_verify[1] - p_left_des[1], 2) +
    //                                  std::pow(p_verify[2] - p_left_des[2], 2));
    //
    //     // Calculate rotation error (Frobenius norm)
    //     // double rot_error = 0.0;
    //     // for (int i = 0; i < 9; ++i)
    //     //   rot_error += std::pow(R_verify[i] - R_left_des[i], 2);
    //     // rot_error = std::sqrt(rot_error);
    //
    //     if (print_debug)
    //     {
    //       RCLCPP_INFO(this->get_logger(),
    //                   "Sol %zu: pos_err=%.6f m, is_ls=%s, q=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]",
    //                   idx, pos_error, sol.is_ls ? "T" : "F", sol.q[0], sol.q[1], sol.q[2],
    //                   sol.q[3], sol.q[4], sol.q[5]);
    //     }
    //
    //     // Check if solution is feasible (within tolerance)
    //     if (pos_error <= pos_tolerance)
    //     {
    //       feasible_indices.push_back(idx);
    //     }
    //   }
    //
    //   // Step 2: Among feasible solutions, find the one closest to current joint configuration
    //   int best_idx = -1;
    //   double min_distance = std::numeric_limits<double>::max();
    //
    //   for (int idx : feasible_indices)
    //   {
    //     auto & sol = solutions_left[idx];
    //
    //     // Calculate distance from current joint position
    //     double distance = 0.0;
    //     for (int i = 0; i < 6; ++i)
    //     {
    //       double diff = sol.q[i] - q_wxai_left_(i);
    //       distance += diff * diff;
    //     }
    //     distance = std::sqrt(distance);
    //
    //     if (distance < min_distance)
    //     {
    //       min_distance = distance;
    //       best_idx = idx;
    //     }
    //   }
    //
    //   // Step 3: Update joint positions with best solution
    //   if (best_idx >= 0)
    //   {
    //     for (int i = 0; i < 6; ++i)
    //     {
    //       q_wxai_left_des_(i) = solutions_left[best_idx].q[i];
    //     }
    //
    //     static int debug_counter = 0;
    //     if (debug_counter++ % 10 == 0)
    //     {
    //       RCLCPP_INFO(this->get_logger(),
    //                   "Left IK: feasible=%zu/%zu, best_is_ls=%s, joint_dist=%.4f",
    //                   feasible_indices.size(), solutions_left.size(),
    //                   solutions_left[best_idx].is_ls ? "true" : "false", min_distance);
    //     }
    //   }
    //   else
    //   {
    //     // No feasible solution found - reset desired pose to current pose
    //     q_wxai_left_des_ = q_wxai_left_;
    //     p_wxai_left_des_ = p_wxai_left_;  // Reset desired pose to prevent drift
    //     R_wxai_left_des_ = R_wxai_left_;
    //     quat_wxai_left_ = Eigen::Quaterniond(R_wxai_left_);
    //     RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
    //                          "No feasible IK solution found for left arm (checked %zu
    //                          solutions)", solutions_left.size());
    //   }
    // }
    // else
    // {
    //   // No IK solution found - reset desired pose to current pose
    //   q_wxai_left_des_ = q_wxai_left_;
    //   p_wxai_left_des_ = p_wxai_left_;  // Reset desired pose to prevent drift
    //   R_wxai_left_des_ = R_wxai_left_;
    //   quat_wxai_left_ = Eigen::Quaterniond(R_wxai_left_);
    // }

    // * Solve IK for right arm using Jacobian method (Damped Least-Squares)
    // Compute Jacobian using Pinocchio
    pin::computeJointJacobians(wxai_right_model_, wxai_right_data_, q_wxai_right_);
    pin::Data::Matrix6x J_right = pin::Data::Matrix6x::Zero(6, wxai_right_model_.nv);
    pin::getFrameJacobian(wxai_right_model_, wxai_right_data_, wxai_right_ee_frame_id_,
                          pin::LOCAL_WORLD_ALIGNED, J_right);

    // Only use first 6 joints (ignore gripper joints)
    Eigen::Matrix<double, 6, 6> J_right_6dof = J_right.block<6, 6>(0, 0);

    // Position error (3D)
    Vec3<double> pos_error_right = p_wxai_right_des_ - p_wxai_right_;

    // Orientation error (axis-angle approximation from quaternions)
    Eigen::Quaterniond q_current_right(R_wxai_right_);
    Eigen::Quaterniond q_desired_right(R_wxai_right_des_);
    Eigen::Quaterniond q_error_right = q_desired_right * q_current_right.conjugate();
    Vec3<double> ori_error_right = q_error_right.vec() * std::copysign(1.0, q_error_right.w());

    // Combined 6D error
    Vec6<double> error_right;
    error_right << pos_error_right, ori_error_right;

    // Damped Least-Squares pseudo-inverse
    Eigen::Matrix<double, 6, 6> JJT_right =
      J_right_6dof * J_right_6dof.transpose() + damping_matrix;
    Vec6<double> delta_q_right =
      ik_scale * J_right_6dof.transpose() * JJT_right.inverse() * error_right;

    // Update joint positions
    for (int i = 0; i < 6; ++i)
    {
      q_wxai_right_des_(i) = q_wxai_right_(i) + delta_q_right(i);
    }

    // * OLD: Geometric IK using ik-geo library (commented out)
    // double p_right_des[3];
    // for (int i = 0; i < 3; ++i)
    //   p_right_des[i] = p_wxai_right_des_(i);

    // double R_right_des[9];
    // for (int i = 0; i < 3; ++i)
    //   for (int j = 0; j < 3; ++j)
    //     R_right_des[i * 3 + j] = R_wxai_right_des_(i, j);

    // std::vector<ik::Solution> solutions_right;
    // ik::Robot wxai_right = ik::Robot::three_parallel_two_intersecting(h_, p_);
    // wxai_right.ik(R_right_des, p_right_des, solutions_right);

    // * [COMMENTED OUT - OLD GEOMETRIC IK SOLUTION SELECTION FOR RIGHT ARM]
    // if (!solutions_right.empty())
    // {
    //   int best_idx = -1;
    //   double min_distance = std::numeric_limits<double>::max();

    //   for (size_t idx = 0; idx < solutions_right.size(); ++idx)
    //   {
    //     auto & sol = solutions_right[idx];
    //     if (sol.is_ls)
    //       continue;

    //     // check joint limits
    //     // if (!is_configuration_valid(sol.q))
    //     //   continue;

    //     double distance = 0.0;
    //     for (int i = 0; i < 6; ++i)
    //     {
    //       double diff = sol.q[i] - q_wxai_right_(i);
    //       distance += diff * diff;
    //     }
    //     distance = std::sqrt(distance);

    //     if (distance < min_distance)
    //     {
    //       min_distance = distance;
    //       best_idx = idx;
    //     }
    //   }

    //   // If no valid exact solution found, try LS solutions with joint limits check
    //   if (best_idx == -1)
    //   {
    //     for (size_t idx = 0; idx < solutions_right.size(); ++idx)
    //     {
    //       auto & sol = solutions_right[idx];

    //       // Only consider LS solutions with valid joint limits
    //       if (!sol.is_ls || !is_configuration_valid(sol.q))
    //         continue;

    //       double distance = 0.0;
    //       for (int i = 0; i < 6; ++i)
    //       {
    //         double diff = sol.q[i] - q_wxai_right_(i);
    //         distance += diff * diff;
    //       }
    //       distance = std::sqrt(distance);

    //       if (distance < min_distance)
    //       {
    //         min_distance = distance;
    //         best_idx = idx;
    //       }
    //     }
    //   }

    //   if (best_idx >= 0)
    //   {
    //     for (int i = 0; i < 6; ++i)
    //     {
    //       q_wxai_right_des_(i) = solutions_right[best_idx].q[i];
    //       // q_wxai_right_(i) = solutions_right[best_idx].q[i];  // Update current config
    //     }

    //     // Verify IK solution with FK
    //     std::array<double, 9> R_verify;
    //     std::array<double, 3> p_verify;
    //     wxai_right.fk(solutions_right[best_idx].q, R_verify, p_verify);

    //     // Calculate position error
    //     // double pos_error = std::sqrt(std::pow(p_verify[0] - p_right_des[0], 2) +
    //     //                              std::pow(p_verify[1] - p_right_des[1], 2) +
    //     //                              std::pow(p_verify[2] - p_right_des[2], 2));

    //     // Calculate rotation error (Frobenius norm)
    //     // double rot_error = 0.0;
    //     // for (int i = 0; i < 9; ++i)
    //     //   rot_error += std::pow(R_verify[i] - R_right_des[i], 2);
    //     // rot_error = std::sqrt(rot_error);

    //     // static int verify_counter = 0;
    //     // if (verify_counter++ % 50 == 0)
    //     // {
    //     //   RCLCPP_INFO(this->get_logger(),
    //     //               "Right IK error: pos=%.4f m, rot=%.4f, solutions=%zu, is_ls=%s",
    //     //               pos_error, rot_error, solutions_right.size(),
    //     //               solutions_right[best_idx].is_ls ? "true" : "false");
    //     // }

    //     // if (pos_error > 0.01)  // 1cm threshold
    //     // {
    //     //   RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
    //     //                        "Large IK position error: %.4f m", pos_error);
    //     // }
    //   }
    //   else
    //   {
    //     // No valid solution found - reset desired pose to current pose
    //     q_wxai_right_des_ = q_wxai_right_;
    //     p_wxai_right_des_ = p_wxai_right_;  // Reset desired pose to prevent drift
    //     R_wxai_right_des_ = R_wxai_right_;
    //     quat_wxai_right_ = Eigen::Quaterniond(R_wxai_right_);
    //     RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
    //                          "No valid IK solution found for right arm within joint limits");
    //   }
    // }
    // else
    // {
    //   // No IK solution found - reset desired pose to current pose
    //   q_wxai_right_des_ = q_wxai_right_;
    //   p_wxai_right_des_ = p_wxai_right_;  // Reset desired pose to prevent drift
    //   R_wxai_right_des_ = R_wxai_right_;
    //   quat_wxai_right_ = Eigen::Quaterniond(R_wxai_right_);
    // }

    // * Publish action
    this->publish_action();

    loop_rate_.sleep();
  }
}

void MobileAlohaTeleop::sub_base_command(const geometry_msgs::msg::Twist::SharedPtr msg)
{
  // Store raw command (will be smoothed in update loop)
  double lin_scale(1.0), ang_scale(0.2);
  if (msg->linear.x > 0.0)
    v_base_cmd_raw_(0) = msg->linear.x / 0.8 * lin_scale;
  else
    v_base_cmd_raw_(0) = msg->linear.x / 0.5 * lin_scale;
  v_base_cmd_raw_(1) = msg->angular.z * ang_scale;
}

void MobileAlohaTeleop::sub_joy_command(const sensor_msgs::msg::Joy::SharedPtr msg)
{
  // Joystick mapping (Xbox controller)
  // Axes: 0=LStickX, 1=LStickY, 2=RStickX, 3=RStickY, 4=LT, 5=RT
  // Buttons: 0=A, 1=B, 2=X, 3=Y, 4=LB, 5=RB, 6=Back, 7=Start, 8=Xbox, 9=LStick, 10=RStick, 11=DpadUp
  constexpr double kLinScale = 0.1, kAngScale = 0.2;
  constexpr double kGripperOpen = 0.044, kGripperClose = 0.01;

  // Helper lambdas
  auto signedBtn = [&](int btn) { return bChangeSign_ ? -msg->buttons[btn] : msg->buttons[btn]; };
  auto btnPair = [&](int pos, int neg) -> double {
    return (msg->buttons[pos] > 0) ? 1.0 : (msg->buttons[neg] > 0) ? -1.0 : 0.0;
  };

  // Sign toggle (Xbox button)
  bChangeSign_ = (msg->buttons[8] > 0);

  // === Left Arm ===
  V_wxai_left_des_(0) = msg->axes[1];         // LStickY: forward/back
  V_wxai_left_des_(1) = msg->axes[0];         // LStickX: left/right
  V_wxai_left_des_(2) = msg->axes[5];         // RT: up/down
  V_wxai_left_des_(3) = -msg->axes[4];        // LT: pitch
  V_wxai_left_des_(4) = signedBtn(4);         // LB: roll
  V_wxai_left_des_(5) = signedBtn(10);        // RStick: yaw
  V_wxai_left_des_.head(3) *= kLinScale;
  V_wxai_left_des_.tail(3) *= kAngScale;
  q_gripper_left_des_ = (msg->buttons[6] > 0) ? kGripperClose : kGripperOpen;  // Back

  // === Right Arm ===
  V_wxai_right_des_(0) = msg->axes[2];        // RStickX: forward/back
  V_wxai_right_des_(1) = msg->axes[3];        // RStickY: left/right
  V_wxai_right_des_(2) = btnPair(0, 2);       // A/X: up/down
  V_wxai_right_des_(3) = btnPair(1, 3);       // B/Y: pitch
  V_wxai_right_des_(4) = signedBtn(5);        // RB: roll
  V_wxai_right_des_(5) = signedBtn(11);       // DpadUp: yaw
  V_wxai_right_des_.head(3) *= kLinScale;
  V_wxai_right_des_.tail(3) *= kAngScale;
  q_gripper_right_des_ = (msg->buttons[7] > 0) ? kGripperClose : kGripperOpen;  // Start
}

void MobileAlohaTeleop::subscribe_observation(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  // Update observed joint positions only
  for (int i = 0; i < 8; ++i)
  {
    q_wxai_left_(i) = msg->position[i + 2];
    q_wxai_right_(i) = msg->position[i + 9];
  }

  // Update current end-effector pose from observed joint positions using FK
  pin::forwardKinematics(wxai_left_model_, wxai_left_data_, q_wxai_left_);
  pin::updateFramePlacements(wxai_left_model_, wxai_left_data_);
  p_wxai_left_ = wxai_left_data_.oMf[wxai_left_ee_frame_id_].translation();
  R_wxai_left_ = wxai_left_data_.oMf[wxai_left_ee_frame_id_].rotation();

  pin::forwardKinematics(wxai_right_model_, wxai_right_data_, q_wxai_right_);
  pin::updateFramePlacements(wxai_right_model_, wxai_right_data_);
  p_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].translation();
  R_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].rotation();

  // Only initialize desired pose on FIRST observation
  if (!observation_received_)
  {
    p_wxai_left_des_ = p_wxai_left_;
    R_wxai_left_des_ = R_wxai_left_;
    quat_wxai_left_ = Eigen::Quaterniond(R_wxai_left_);

    p_wxai_right_des_ = p_wxai_right_;
    R_wxai_right_des_ = R_wxai_right_;
    quat_wxai_right_ = Eigen::Quaterniond(R_wxai_right_);

    // RCLCPP_INFO(
    //   this->get_logger(),
    //   "[First Observation] Left arm: q=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f], p=[%.3f,%.3f,%.3f]",
    //   q_wxai_left_(0), q_wxai_left_(1), q_wxai_left_(2), q_wxai_left_(3), q_wxai_left_(4),
    //   q_wxai_left_(5), p_wxai_left_(0), p_wxai_left_(1), p_wxai_left_(2));

    observation_received_ = true;
  }
}

void MobileAlohaTeleop::publish_action()
{
  msg_action_.header.stamp = this->now();
  // ! base command is also published as position for convenience
  for (int i = 0; i < kBaseActionDim; ++i)
    msg_action_.position[i] = v_base_des_(i);

  for (int i = 0; i < 6; ++i)
    msg_action_.position[i + 2] = q_wxai_left_des_(i);
  msg_action_.position[8] = q_gripper_left_des_;

  for (int i = 0; i < 6; ++i)
    msg_action_.position[i + 9] = q_wxai_right_des_(i);
  msg_action_.position[15] = q_gripper_right_des_;

  pub_action_->publish(msg_action_);
}

// void MobileAlohaTeleop::jacobian_ik()
// {
//   pin::forwardKinematics(wxai_left_model_, wxai_left_data_, q_wxai_left_);
//   pin::updateFramePlacements(wxai_left_model_, wxai_left_data_);
//   pin::computeJointJacobians(wxai_left_model_, wxai_left_data_, q_wxai_left_);
//   pin::getFrameJacobian(wxai_left_model_, wxai_left_data_, wxai_left_ee_frame_id_,
//                         pin::ReferenceFrame::LOCAL_WORLD_ALIGNED, J_wxai_left_);
//   Mat6<double> J_wxai_left = J_wxai_left_.block<6, 6>(0, 0);
//   Mat6<double> J_wxai_left_pinv = J_wxai_left.completeOrthogonalDecomposition().pseudoInverse();
//   // dq_wxai_left_des_ = J_wxai_left.inverse() * V_wxai_left_des_;
//   dq_wxai_left_des_ = J_wxai_left_pinv * V_wxai_left_des_;
//   // q_wxai_left_des_ = q_wxai_left_.head(6) + dq_wxai_left_des_ * dt_;
//   q_wxai_left_des_ = dq_wxai_left_des_ * dt_;

//   pin::forwardKinematics(wxai_right_model_, wxai_right_data_, q_wxai_right_);
//   pin::updateFramePlacements(wxai_right_model_, wxai_right_data_);
//   pin::computeJointJacobians(wxai_right_model_, wxai_right_data_, q_wxai_right_);
//   pin::getFrameJacobian(wxai_right_model_, wxai_right_data_, wxai_right_ee_frame_id_,
//                         pin::ReferenceFrame::LOCAL_WORLD_ALIGNED, J_wxai_right_);
//   Mat6<double> J_wxai_right = J_wxai_right_.block<6, 6>(0, 0);
//   Mat6<double> J_wxai_right_pinv =
//   J_wxai_right.completeOrthogonalDecomposition().pseudoInverse();
//   // dq_wxai_right_des_ = J_wxai_right.inverse() * V_wxai_right_des_;
//   dq_wxai_right_des_ = J_wxai_right_pinv * V_wxai_right_des_;
//   // q_wxai_right_des_ = q_wxai_right_.head(6) + dq_wxai_right_des_ * dt_;
//   q_wxai_right_des_ = dq_wxai_right_des_ * dt_;
// }