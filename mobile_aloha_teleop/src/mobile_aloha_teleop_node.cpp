// #include <chrono>
// #include <iostream>
// #include <memory>
// #include <string>
// #include <thread>

#include "mobile_aloha_teleop.hpp"

using namespace std;

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<MobileAlohaTeleop>();
  rclcpp::spin(node);
  rclcpp::shutdown();

  return 0;
}
