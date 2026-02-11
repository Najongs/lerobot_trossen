#pragma once

/* ROS2 Packages */
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

/* C++ STL */
#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/* MuJoCo-related */
#include "array_safety.h"
#include "simulate.h"

/* Common */
// #include "eigen_types.hpp"
#include "mobile_aloha_params.hpp"

using namespace std::chrono_literals;
namespace mj = ::mujoco;

class MobileAlohaMujoco : public rclcpp::Node
{
private:
  //* ----- MuJoCo Interface -----------------------------------------------------------------------
  mj::Simulate * sim_;
  mjModel * m_ = nullptr;
  mjData * d_ = nullptr;
  mjModel * loadModel(const char * filename);

  static MobileAlohaMujoco * instance_;
  static void controlCallback(const mjModel * m, mjData * d);
  void write();  // copy member variable to mujoco data
  void read();   // copy mujoco data to member variable

  //* ----- Camera Rendering -----------------------------------------------------------------------
  void renderCameraViewports(mjvScene * scene, mjrContext * context);
  std::vector<std::string> camera_names_ = {"top_cam", "wrist_cam_left", "wrist_cam_right"};
  int camera_width_ = 320;   // 0.5 * 640
  int camera_height_ = 240;  // 0.5 * 480

  //* ----- Camera Image Publishing -----------------------------------------------------------------
  std::vector<rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr> pub_camera_images_;
  void publishCameraImages();

  //* ----- ROS Interface --------------------------------------------------------------------------
  rclcpp::Rate loop_rate_;
  const double dt_ = 0.002;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_action_;
  void subscribe_action(const sensor_msgs::msg::JointState::SharedPtr msg);
  double unnormalize_gripper(const double position);
  void unwrap_action();
  std::vector<double> action_;     // action space command 16-dim
  std::vector<double> mj_action_;  // mujoco command 19-dim
  double theta_base_des_ = 0.0;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_observation_;
  sensor_msgs::msg::JointState msg_observation_;
  void publish_observation();
  double normalize_gripper(const double position);
  void wrap_observation();
  std::vector<double> obs_;     // observation space 19-dim
  std::vector<double> mj_obs_;  // mujoco observation 19-dim
  double theta_base_mes_ = 0.0;

  //* ----- Utils ----------------------------------------------------------------------------------
  // void print_camera_view()
  // {
  //   std::cout << "azimuth: " << sim_->cam.azimuth << " distance: " << sim_->cam.distance
  //             << " elevation: " << sim_->cam.elevation << " lookat: " << sim_->cam.lookat[0] <<
  //             ", "
  //             << sim_->cam.lookat[1] << ", " << sim_->cam.lookat[2] << std::endl;
  // }

public:
  MobileAlohaMujoco(mj::Simulate * sim, const double Hz);
  ~MobileAlohaMujoco() = default;

  void physicsThread(const char * filename);
  void physicsLoop();
  void spinnerLoop();
};
