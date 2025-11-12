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
    wxai_left_ee_frame_id_ = wxai_left_model_.getFrameId("ee_gripper_link", pin::FrameType::BODY);

    pin::urdf::buildModel(urdf_filename_, wxai_right_model_);
    wxai_right_data_ = pin::Data(wxai_right_model_);
    wxai_right_ee_frame_id_ = wxai_right_model_.getFrameId("ee_gripper_link", pin::FrameType::BODY);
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
  pub_action_ = this->create_publisher<sensor_msgs::msg::JointState>("mobile_aloha/action", 10);
  msg_action_.name.resize(kActionDim);
  msg_action_.position.resize(kActionDim);
  msg_action_.velocity.resize(kActionDim);
  msg_action_.effort.resize(kActionDim);

  timer_ = this->create_wall_timer(2ms, std::bind(&MobileAlohaTeleop::publish_action, this));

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
  q_gripper_right_des_ = msg->buttons[7];

  // cout << "dx_wxai_left_des_: " << dx_wxai_left_des_.transpose() << endl;
  // cout << "dx_wxai_right_des_: " << dx_wxai_right_des_.transpose() << endl << endl;
}

void MobileAlohaTeleop::subscribe_observation(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  q_wxai_left_ = Eigen::Map<const Vec8<double>>(msg->position.data() + 2);
  q_wxai_right_ = Eigen::Map<const Vec8<double>>(msg->position.data() + 9);
  // cout << "q_wxai_left_: " << q_wxai_left_.transpose() << endl;
  // cout << "q_wxai_right_: " << q_wxai_right_.transpose() << endl << endl;
}

void MobileAlohaTeleop::publish_action()
{
  this->jacobian_ik();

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

void MobileAlohaTeleop::jacobian_ik()
{
  pin::forwardKinematics(wxai_left_model_, wxai_left_data_, q_wxai_left_, Vec8<double>::Zero());
  pin::updateFramePlacements(wxai_left_model_, wxai_left_data_);
  pin::computeJointJacobians(wxai_left_model_, wxai_left_data_, q_wxai_left_);
  pin::getFrameJacobian(wxai_left_model_, wxai_left_data_, wxai_left_ee_frame_id_,
                        pin::ReferenceFrame::LOCAL_WORLD_ALIGNED, J_wxai_left_);
  // cout << "J_wxai_left_:\n" << J_wxai_left_ << endl;
  Mat6<double> J_wxai_left = J_wxai_left_.block<6, 6>(0, 0);
  Mat6<double> J_wxai_left_pinv = J_wxai_left.completeOrthogonalDecomposition().pseudoInverse();
  // dq_wxai_left_des_ = J_wxai_left.inverse() * dx_wxai_left_des_;
  dq_wxai_left_des_ = J_wxai_left_pinv * dx_wxai_left_des_;
  // cout << "dq_wxai_left_des_: " << dq_wxai_left_des_.transpose() << endl;
  // q_wxai_left_des_ = q_wxai_left_.head(6) + dq_wxai_left_des_ * dt_;
  q_wxai_left_des_ = dq_wxai_left_des_ * dt_;

  // cout << "q_wxai_left_des_: " << q_wxai_left_des_.transpose() << endl;

  pin::forwardKinematics(wxai_right_model_, wxai_right_data_, q_wxai_right_, Vec8<double>::Zero());
  pin::updateFramePlacements(wxai_right_model_, wxai_right_data_);
  pin::computeJointJacobians(wxai_right_model_, wxai_right_data_, q_wxai_right_);
  pin::getFrameJacobian(wxai_right_model_, wxai_right_data_, wxai_right_ee_frame_id_,
                        pin::ReferenceFrame::LOCAL_WORLD_ALIGNED, J_wxai_right_);
  // cout << "J_wxai_right_:\n" << J_wxai_right_ << endl << endl;
  Mat6<double> J_wxai_right = J_wxai_right_.block<6, 6>(0, 0);
  Mat6<double> J_wxai_right_pinv = J_wxai_right.completeOrthogonalDecomposition().pseudoInverse();
  // dq_wxai_right_des_ = J_wxai_right.inverse() * dx_wxai_right_des_;
  dq_wxai_right_des_ = J_wxai_right_pinv * dx_wxai_right_des_;
  // cout << "dq_wxai_right_des_: " << dq_wxai_right_des_.transpose() << endl << endl;
  // q_wxai_right_des_ = q_wxai_right_.head(6) + dq_wxai_right_des_ * dt_;
  q_wxai_right_des_ = dq_wxai_right_des_ * dt_;

  // cout << "q_wxai_right_des_: " << q_wxai_right_des_.transpose() << endl << endl;
}