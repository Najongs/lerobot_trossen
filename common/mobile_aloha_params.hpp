#pragma once

#include <algorithm>
#include <array>

namespace mobile_aloha
{
// 6 (left wxai) + 1 (left gripper) + 6 (right wxai) + 1 (right gripper) + 2 (base)
constexpr int kActionDim = 16;
constexpr int kMujocoDim = 19;  // 3 (base) + 6x2 (wxai) + 2x2 (gripper)
constexpr int kBaseActionDim = 2;
constexpr int kBaseMujocoDim = 3;
constexpr int kWXaiActionDim = 14;  // 6 (left wxai) + 6 (right wxai) + 2 (gripper)
constexpr int kWXaiMujocoDim = 16;  // 6 (left wxai) + 6 (right wxai) + 4 (gripper)

constexpr double kGripperPositionOpen = 0.02;
constexpr double kGripperPositionClose = 0.015;

constexpr double kBaseLinVelMax = 1.0;
constexpr double kBaseAngVelMax = 1.0;

// Joint limits structure
struct JointLimits
{
  double min_pos;    // [rad]
  double max_pos;    // [rad]
  double max_vel;    // [rad/s]
  double max_effort; // [Nm]
};

// WidowX AI joint limits
constexpr std::array<JointLimits, 6> kWXaiJointLimits = {{
  {-3.1416,  3.1416, 6.2832, 27.0},  // joint_0
  { 0.0,     3.1416, 6.2832, 27.0},  // joint_1
  { 0.0,     2.3562, 6.2832, 27.0},  // joint_2
  {-1.5708,  1.5708, 9.4248,  7.0},  // joint_3
  {-1.5708,  1.5708, 9.4248,  7.0},  // joint_4
  {-3.1416,  3.1416, 9.4248,  7.0}   // joint_5
}};

// Utility functions for joint limit checking
inline bool is_within_limits(int joint_idx, double q)
{
  if (joint_idx < 0 || joint_idx >= 6)
    return false;
  return q >= kWXaiJointLimits[joint_idx].min_pos &&
         q <= kWXaiJointLimits[joint_idx].max_pos;
}

inline double clamp_position(int joint_idx, double q)
{
  if (joint_idx < 0 || joint_idx >= 6)
    return q;
  return std::clamp(q,
                    kWXaiJointLimits[joint_idx].min_pos,
                    kWXaiJointLimits[joint_idx].max_pos);
}

// Check if all joints in configuration are within limits
template<typename ArrayLike>
inline bool is_configuration_valid(const ArrayLike& q)
{
  for (int i = 0; i < 6; ++i)
  {
    if (!is_within_limits(i, q[i]))
      return false;
  }
  return true;
}

// Clamp entire configuration to joint limits
template<typename ArrayLike>
inline void clamp_configuration(ArrayLike& q)
{
  for (int i = 0; i < 6; ++i)
  {
    q[i] = clamp_position(i, q[i]);
  }
}

}  // namespace mobile_aloha