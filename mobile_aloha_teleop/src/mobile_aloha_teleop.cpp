#include "mobile_aloha_teleop.hpp"

#include <iostream>

using namespace std;
using namespace mobile_aloha;

namespace pin = pinocchio;

MobileAlohaTeleop::MobileAlohaTeleop() : Node("mobile_aloha_teleop")
{
  // * Build bimanual WXAI model from URDF
  std::string root_path = PROJECT_ROOT_DIR;
  urdf_filename_ = root_path + "/assets/model/urdf/wxai_base.urdf";
  try
  {
    pin::urdf::buildModel(urdf_filename_, wxai_left_model_);
    wxai_left_data_ = pin::Data(wxai_left_model_);
    pin::urdf::buildModel(urdf_filename_, wxai_right_model_);
    wxai_right_data_ = pin::Data(wxai_right_model_);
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

  sub_joint_state_ = this->create_subscription<sensor_msgs::msg::JointState>(
    "mobile_aloha/observation", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
    std::bind(&MobileAlohaTeleop::sub_joint_state, this, std::placeholders::_1));

  // * Define Publisher
  const auto qos_action = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  pub_action_ = this->create_publisher<sensor_msgs::msg::JointState>("mobile_aloha/action", 10);
  msg_action_.name.resize(kActionDim);
  msg_action_.position.resize(kActionDim);
  msg_action_.velocity.resize(kActionDim);
  msg_action_.effort.resize(kActionDim);

  timer_ = this->create_wall_timer(2ms, std::bind(&MobileAlohaTeleop::pub_action_command, this));

  RCLCPP_INFO(this->get_logger(), "MobileAlohaTeleop initialized");
}

void MobileAlohaTeleop::sub_base_command(const geometry_msgs::msg::Twist::SharedPtr msg)
{
  v_base_des_(0) = msg->linear.x;
  v_base_des_(1) = msg->angular.z;
}

void MobileAlohaTeleop::sub_joy_command(const sensor_msgs::msg::Joy::SharedPtr msg)
{
  bChangeSign_ = (msg->buttons[8] > 0);

  dx_wxai_left_des_(0) = msg->axes[1];
  dx_wxai_left_des_(1) = msg->axes[0];
  dx_wxai_left_des_(2) = msg->axes[4];
  dx_wxai_left_des_(3) = (bChangeSign_ == false) ? msg->buttons[3] : -msg->buttons[3];
  dx_wxai_left_des_(4) = (bChangeSign_ == false) ? msg->buttons[2] : -msg->buttons[2];
  dx_wxai_left_des_(5) = (bChangeSign_ == false) ? msg->buttons[4] : -msg->buttons[4];
  q_gripper_left_des_ = msg->buttons[6];

  dx_wxai_right_des_(0) = msg->axes[2];
  dx_wxai_right_des_(1) = msg->axes[3];
  dx_wxai_right_des_(2) = msg->axes[5];
  dx_wxai_right_des_(3) = (bChangeSign_ == false) ? msg->buttons[0] : -msg->buttons[0];
  dx_wxai_right_des_(4) = (bChangeSign_ == false) ? msg->buttons[1] : -msg->buttons[1];
  dx_wxai_right_des_(5) = (bChangeSign_ == false) ? msg->buttons[5] : -msg->buttons[5];
  q_gripper_left_des_ = msg->buttons[7];
}

void MobileAlohaTeleop::sub_joint_state(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  // q_wxai_left_ = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(msg->position.data());
  // q_wxai_right_ = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(msg->position.data() + 6);
}

void MobileAlohaTeleop::pub_action_command()
{
  this->jacobian_ik();

  msg_action_.header.stamp = this->now();
  // ! base command is also published as position for convenience
  msg_action_.position[0] = v_base_des_(0);
  msg_action_.position[1] = v_base_des_(1);
  msg_action_.position[2] = q_wxai_left_des_(0);
  // ...
  msg_action_.position[7] = q_wxai_left_des_(5);
  msg_action_.position[8] = q_gripper_left_des_;

  msg_action_.position[9] = q_wxai_right_des_(0);
  // ...
  msg_action_.position[14] = q_wxai_right_des_(5);
  msg_action_.position[15] = q_gripper_right_des_;
  pub_action_->publish(msg_action_);
}

void MobileAlohaTeleop::jacobian_ik()
{
  dq_wxai_left_des_ = J_wxai_left_.inverse() * dx_wxai_left_des_;
  dq_wxai_right_des_ = J_wxai_right_.inverse() * dx_wxai_right_des_;

  q_wxai_left_des_ = q_wxai_left_ + dq_wxai_left_des_ * dt_;
  q_wxai_right_des_ = q_wxai_right_ + dq_wxai_right_des_ * dt_;
}