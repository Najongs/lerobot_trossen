
#include "mobile_aloha_teleop.hpp"

int main(int argc, char ** argv)
{
  try
  {
    rclcpp::init(argc, argv);
    const double Hz = 500.0;  // Lower rate to match observation frequency
    auto node = std::make_shared<MobileAlohaTeleop>(Hz);

    if (!node)
      throw std::runtime_error("Failed to create MobileAlohaTeleop node");

    node->update();
    rclcpp::shutdown();
    return 0;
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(rclcpp::get_logger("mobile_aloha_teleop"), "Error: %s", e.what());
    return 1;
  }
}
