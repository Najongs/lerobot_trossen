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
  // * IK-GEO
  // h_ = {
  //   0, 0,  1,   // joint_0
  //   0, 1,  0,   // joint_1
  //   0, -1, 0,   // joint_2
  //   0, -1, 0,   // joint_3
  //   0, 0,  -1,  // joint_4
  //   1, 0,  0    // joint_5
  // };
  // p_ = {
  //   0.0,     0.0, 0.05725,  // base -> link_1 (joint_0 origin from URDF)
  //   0.02,    0.0, 0.04625,  // link_1 -> link_2
  //   -0.264,  0.0, 0.0,      // link_2 -> link_3
  //   0.245,   0.0, 0.06,     // link_3 -> link_4
  //   0.06775, 0.0, 0.0455,   // link_4 -> link_5
  //   0.02895, 0.0, -0.0455,  // link_5 -> link_6 (flange)
  //   0.154,   0.0, 0.0       // link_6 -> ee_gripper_link (matching URDF)
  // };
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
    // cout << "p_wxai_left_: " << p_wxai_left_.transpose() << endl;
    R_wxai_left_ = wxai_left_data_.oMf[wxai_left_ee_frame_id_].rotation();
    pin::forwardKinematics(wxai_right_model_, wxai_right_data_, q_wxai_right_);
    pin::updateFramePlacements(wxai_right_model_, wxai_right_data_);
    p_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].translation();
    R_wxai_right_ = wxai_right_data_.oMf[wxai_right_ee_frame_id_].rotation();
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

  // const auto qos_obs = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  // sub_observation_ = this->create_subscription<sensor_msgs::msg::JointState>(
  //   "mobile_aloha/observation", qos_obs,
  //   std::bind(&MobileAlohaTeleop::subscribe_observation, this, std::placeholders::_1));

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
    // cout << "dt: " << dt << " [s] loop_time: " << loop_time_ << " [s]" << endl;
    loop_time_ += dt;
    prev_time = current_time;

    // * Update desired pose by joystick command
    Vec3<double> v_wxai_left_des = V_wxai_left_des_.head(3);
    Vec3<double> w_wxai_left_des = V_wxai_left_des_.tail(3);
    p_wxai_left_ += v_wxai_left_des * dt;
    cout << "p_wxai_left_: " << p_wxai_left_.transpose() << endl;
    quat_wxai_left_ = ori::get_new_quaternion(quat_wxai_left_, w_wxai_left_des, dt);
    R_wxai_left_ = ori::quaternion_to_rotation(quat_wxai_left_);
    // R_wxai_left_ = R_wxai_left_ * RotMat<double>::Exp(w_wxai_left_des * dt);
    // cout << "R_wxai_left_:\n" << R_wxai_left_ << endl;

    Vec3<double> v_wxai_right_des = V_wxai_right_des_.head(3);
    Vec3<double> w_wxai_right_des = V_wxai_right_des_.tail(3);
    p_wxai_right_ += v_wxai_right_des * dt;
    quat_wxai_right_ = ori::get_new_quaternion(quat_wxai_right_, w_wxai_right_des, dt);
    R_wxai_right_ = ori::quaternion_to_rotation(quat_wxai_right_);
    // cout << "R_wxai_right_:\n" << R_wxai_right_ << endl;

    // TODO: update joint position by IK-GEO
    double p_left_des[3], p_right_des[3];
    for (int i = 0; i < 3; ++i)
    {
      p_left_des[i] = p_wxai_left_(i);
      p_right_des[i] = p_wxai_right_(i);
    }
    double R_left_des[9], R_right_des[9];
    for (int i = 0; i < 3; ++i)
    {
      for (int j = 0; j < 3; ++j)
      {
        R_left_des[i * 3 + j] = R_wxai_left_(i, j);
        R_right_des[i * 3 + j] = R_wxai_right_(i, j);
      }
    }
    // for (int i = 0; i < 9; ++i)
    //   cout << R_left_des[i] << " ";
    // cout << endl;
    // for (int i = 0; i < 3; ++i)
    //   cout << p_left_des[i] << " ";
    // cout << endl;
    // * Solve IK for left arm
    std::vector<ik::Solution> solutions_left;
    ik::Robot wxai_left = ik::Robot::three_parallel_two_intersecting(h_, p_);
    wxai_left.ik(R_left_des, p_left_des, solutions_left);

    if (!solutions_left.empty())
    {
      // Find best solution: closest to current joint position and not LS
      int best_idx = -1;
      double min_distance = std::numeric_limits<double>::max();

      for (size_t idx = 0; idx < solutions_left.size(); ++idx)
      {
        auto & sol = solutions_left[idx];

        // Skip least-squares solutions (prefer exact solutions)
        if (sol.is_ls)
          continue;

        // Calculate distance from current joint position
        double distance = 0.0;
        for (int i = 0; i < 6; ++i)
        {
          double diff = sol.q[i] - q_wxai_left_(i);
          distance += diff * diff;
        }
        distance = std::sqrt(distance);

        if (distance < min_distance)
        {
          min_distance = distance;
          best_idx = idx;
        }
      }

      // If no exact solution, use first LS solution
      if (best_idx == -1 && !solutions_left.empty())
        best_idx = 0;

      // Update joint positions with best solution
      if (best_idx >= 0)
      {
        for (int i = 0; i < 6; ++i)
          q_wxai_left_des_(i) = solutions_left[best_idx].q[i];
      }
    }

    // * Solve IK for right arm
    std::vector<ik::Solution> solutions_right;
    ik::Robot wxai_right = ik::Robot::three_parallel_two_intersecting(h_, p_);
    wxai_right.ik(R_right_des, p_right_des, solutions_right);

    if (!solutions_right.empty())
    {
      int best_idx = -1;
      double min_distance = std::numeric_limits<double>::max();

      for (size_t idx = 0; idx < solutions_right.size(); ++idx)
      {
        auto & sol = solutions_right[idx];
        if (sol.is_ls)
          continue;

        double distance = 0.0;
        for (int i = 0; i < 6; ++i)
        {
          double diff = sol.q[i] - q_wxai_right_(i);
          distance += diff * diff;
        }
        distance = std::sqrt(distance);

        if (distance < min_distance)
        {
          min_distance = distance;
          best_idx = idx;
        }
      }

      if (best_idx == -1 && !solutions_right.empty())
        best_idx = 0;

      if (best_idx >= 0)
      {
        for (int i = 0; i < 6; ++i)
          q_wxai_right_des_(i) = solutions_right[best_idx].q[i];
      }
    }

    // * Publish action
    this->publish_action();

    loop_rate_.sleep();
  }
}

void MobileAlohaTeleop::sub_base_command(const geometry_msgs::msg::Twist::SharedPtr msg)
{
  double scale = 0.5;
  if (msg->linear.x > 0.0)
    v_base_des_(0) = msg->linear.x / 0.8 * scale;
  else
    v_base_des_(0) = msg->linear.x / 0.5 * scale;
  // v_base_des_(0) = msg->linear.x;
  v_base_des_(1) = msg->angular.z * scale;
}

void MobileAlohaTeleop::sub_joy_command(const sensor_msgs::msg::Joy::SharedPtr msg)
{
  bChangeSign_ = (msg->buttons[8] > 0);

  double scale = 0.05;

  V_wxai_left_des_(0) = msg->axes[1];
  V_wxai_left_des_(1) = msg->axes[0];
  V_wxai_left_des_(2) = msg->axes[4];
  V_wxai_left_des_(3) = (bChangeSign_ == false) ? msg->buttons[3] : -msg->buttons[3];
  V_wxai_left_des_(4) = (bChangeSign_ == false) ? msg->buttons[2] : -msg->buttons[2];
  V_wxai_left_des_(5) = (bChangeSign_ == false) ? msg->buttons[4] : -msg->buttons[4];
  V_wxai_left_des_ *= scale;
  q_gripper_left_des_ = msg->buttons[6];
  // cout << "V_left: " << V_wxai_left_des_.transpose() << endl;

  V_wxai_right_des_(0) = msg->axes[2];
  V_wxai_right_des_(1) = msg->axes[3];
  V_wxai_right_des_(2) = msg->axes[5];
  V_wxai_right_des_(3) = (bChangeSign_ == false) ? msg->buttons[0] : -msg->buttons[0];
  V_wxai_right_des_(4) = (bChangeSign_ == false) ? msg->buttons[1] : -msg->buttons[1];
  V_wxai_right_des_(5) = (bChangeSign_ == false) ? msg->buttons[5] : -msg->buttons[5];
  V_wxai_right_des_ *= scale;
  q_gripper_right_des_ = msg->buttons[7];
  // cout << "V_right: " << V_wxai_right_des_.transpose() << endl ;
}

// void MobileAlohaTeleop::subscribe_observation(const sensor_msgs::msg::JointState::SharedPtr msg)
// {
//   q_wxai_left_ = Eigen::Map<const Vec8<double>>(msg->position.data() + 2);
//   q_wxai_right_ = Eigen::Map<const Vec8<double>>(msg->position.data() + 9);
// }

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