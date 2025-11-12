#pragma once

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

}  // namespace mobile_aloha