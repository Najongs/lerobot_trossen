#pragma once

/* ROS2 Packages */
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>

#include <joy/joy.hpp>
// #include <keyboard_handler/keyboard_handler.hpp>
// #include <keyboard_handler/keyboard_handler_unix_impl.hpp>

/* C++ STL */
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <thread>

/* Dependencies */
#include "ik_geo.h"
#include "pinocchio/algorithm/frames.hpp"  // updateFramePlacements
#include "pinocchio/parsers/urdf.hpp"      // create model from URDF

/* Common */
#include "eigen_types.hpp"
#include "mobile_aloha_params.hpp"

using namespace std::chrono_literals;

class MobileAlohaTeleop : public rclcpp::Node
{
public:
  MobileAlohaTeleop(const double Hz);
  ~MobileAlohaTeleop() = default;

  void update();

private:
  // const double dt_ = 0.002;
  rclcpp::Rate loop_rate_;
  double loop_time_ = 0.0;

  // std::unique_ptr<ik_geo::Robot> wxai_left_, wxai_right_;
  double h_[18] = {
    0, 0,  1,   // joint_0
    0, 1,  0,   // joint_1
    0, -1, 0,   // joint_2
    0, -1, 0,   // joint_3
    0, 0,  -1,  // joint_4
    1, 0,  0    // joint_5
  };
  double p_[21] = {
    0.0,     0.0, 0.05725,  // base -> link_1 (joint_0 origin from URDF)
    0.02,    0.0, 0.04625,  // link_1 -> link_2
    -0.264,  0.0, 0.0,      // link_2 -> link_3
    0.245,   0.0, 0.06,     // link_3 -> link_4
    0.06775, 0.0, 0.0455,   // link_4 -> link_5
    0.02895, 0.0, -0.0455,  // link_5 -> link_6 (flange)
    0.154,   0.0, 0.0       // link_6 -> ee_gripper_link (matching URDF)
  };

  pinocchio::Model wxai_left_model_, wxai_right_model_;
  pinocchio::Data wxai_left_data_, wxai_right_data_;
  std::string urdf_filename_;

  pinocchio::FrameIndex wxai_left_ee_frame_id_, wxai_right_ee_frame_id_;
  Eigen::Quaternion<double> quat_wxai_left_, quat_wxai_right_;

  // KeyboardHandler keyboard_handler_;

  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr sub_joy_;
  void sub_joy_command(const sensor_msgs::msg::Joy::SharedPtr msg);
  Vec6<double> V_wxai_left_des_, V_wxai_right_des_;  // end-effector twist in {W}
  Vec8<double> q_wxai_left_des_, q_wxai_right_des_;
  double q_gripper_left_des_ = 0.044, q_gripper_right_des_ = 0.044;  // gripper open by default
  bool bChangeSign_;

  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_base_cmd_;
  void sub_base_command(const geometry_msgs::msg::Twist::SharedPtr msg);
  Vec2<double> v_base_des_;        // (v, w) in base frame - smoothed output
  Vec2<double> v_base_cmd_raw_;    // raw command from key_teleop
  double base_cmd_alpha_ = 0.1;    // smoothing factor (0.05-0.2 recommended)

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_observation_;
  void subscribe_observation(const sensor_msgs::msg::JointState::SharedPtr msg);
  bool observation_received_ = false;  // Flag to check if first observation received
  Vec8<double> q_wxai_left_, q_wxai_right_;
  Vec3<double> p_wxai_left_, p_wxai_right_;          // Current pose from observation
  Vec3<double> p_wxai_left_des_, p_wxai_right_des_;  // Desired pose from twist integration
  Eigen::Matrix<double, 3, 3> R_wxai_left_, R_wxai_right_;          // Current
  Eigen::Matrix<double, 3, 3> R_wxai_left_des_, R_wxai_right_des_;  // Desired
  // Vec6<double> q_wxai_left_des_, q_wxai_right_des_;

  // Mat68<double> J_wxai_left_, J_wxai_right_;
  // Vec6<double> dq_wxai_left_des_, dq_wxai_right_des_;
  // void jacobian_ik();

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_action_;
  sensor_msgs::msg::JointState msg_action_;
  void publish_action();
};
