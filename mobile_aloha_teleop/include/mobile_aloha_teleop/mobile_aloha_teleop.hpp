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
  MobileAlohaTeleop();
  ~MobileAlohaTeleop() = default;

  void update();

private:
  pinocchio::Model wxai_left_model_, wxai_right_model_;
  pinocchio::Data wxai_left_data_, wxai_right_data_;
  std::string urdf_filename_;
  const double dt_ = 0.002;

  pinocchio::FrameIndex wxai_left_ee_frame_id_, wxai_right_ee_frame_id_;

  // KeyboardHandler keyboard_handler_;

  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr sub_joy_;
  void sub_joy_command(const sensor_msgs::msg::Joy::SharedPtr msg);
  Vec6<double> V_wxai_left_des_, V_wxai_right_des_;  // end-effector twist in {W}
  double q_gripper_left_des_, q_gripper_right_des_;  // normalized command to [0, 1]
  bool bChangeSign_;

  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_base_cmd_;
  void sub_base_command(const geometry_msgs::msg::Twist::SharedPtr msg);
  Vec2<double> v_base_des_;  // (v, w) in base frame

  // rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_observation_;
  // void subscribe_observation(const sensor_msgs::msg::JointState::SharedPtr msg);
  // Vec8<double> q_wxai_left_, q_wxai_right_;

  Vec8<double> q_wxai_left_, q_wxai_right_;
  Vec3<double> p_wxai_left_, p_wxai_right_;
  RotMat<double> R_wxai_left_, R_wxai_right_;
  // Vec6<double> q_wxai_left_des_, q_wxai_right_des_;

  // Mat68<double> J_wxai_left_, J_wxai_right_;
  // Vec6<double> dq_wxai_left_des_, dq_wxai_right_des_;
  // void jacobian_ik();

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_action_;
  sensor_msgs::msg::JointState msg_action_;
  void publish_action();
};
