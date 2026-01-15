#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "ik_geo.h"
#include "pinocchio/algorithm/frames.hpp"  // updateFramePlacements
#include "pinocchio/parsers/urdf.hpp"      // create model from URDF

#include "eigen_types.hpp"

namespace pin = pinocchio;
namespace ik = ik_geo;

using namespace std;

int main()
{
  std::array<double, 6> q_des = { 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };

  // * Pinocchio for ground truth
  pin::Model model;
  pin::Data data;

  std::string root_path = PROJECT_ROOT_DIR;
  std::string urdf_filename = root_path + "/assets/model/urdf/wxai_base.urdf";
  // std::string ee_frame_name = "ee_gripper_link";
  std::string ee_frame_name = "link_6";

  pin::urdf::buildModel(urdf_filename, model);
  data = pin::Data(model);

  Vec8<double> q_pin = pin::neutral(model);
  for (int i = 0; i < 6; ++i)
    q_pin(i) = q_des[i];

  // cout << "q: " << q.transpose() << endl;
  pin::forwardKinematics(model, data, q_pin);
  pin::updateFramePlacements(model, data);
  Eigen::Matrix<double, 3, 3> R_pin = data.oMf[model.getFrameId(ee_frame_name)].rotation();
  Vec3<double> p_pin = data.oMf[model.getFrameId(ee_frame_name)].translation();
  cout << "Ground Truth Rotation Matrix:\n" << R_pin << endl;
  cout << "Ground Truth Position Vector:\n" << p_pin.transpose() << endl << endl;

  // std::vector<double> h(6), p(7);
  std::array<std::string, 6> joint_names = { "joint_0", "joint_1", "joint_2",
                                             "joint_3", "joint_4", "joint_5" };
  // pin::JointIndex joint_idx = model.getJointId(joint_name);
  // cout << "joint_idx: " << joint_idx << endl;
  // pin::JointModelVector joint = model.joints[joint_idx]; // !

  // for (int i = 0; i < 6; ++i)
  // {
  //   pin::JointIndex joint_id = model.getJointId(joint_names[i]);
  //   // cout << "joint_names[" << i << "]: " << joint_names[i] << " -> " << joint_id << endl;
  //   Vec3<int> axis(0, 0, 1);
  //   Eigen::Matrix<double, 3, 3> R = data.oMf[joint_id].rotation();
  //   cout << "R:\n" << R << endl;
  // }
  // cout << endl;

  // * Identify (h, p) of WidowX AI leader arm
  // TODO: test IK of WXAI arm
  // double h[8] = [
  //   [ 0.0, 0.0, 1.0 ],   // joint_0
  //   [ 0.0, 1.0, 0.0 ],   // joint_1
  //   [ 0, -1, 0 ],        // joint_2
  //   [ 0.0, -1.0, 0.0 ],  // joint_3
  //   [ 0.0, 0.0, -1.0 ],  // joint_4
  //   [ 0.0, 1.0, 0.0 ],   // joint_5
  //   [ 0.0, 0.0, 1.0 ],   // ee_gripper_link
  //   [ 0.0, 0.0, 1.0 ]    // ee_gripper_link
  // ];
  // double p[9] = [
  //   [ 0.0, 0.0, 0.0 ],      //
  //   [ 0.02, 0.0, 0.1035 ],  //
  //   [ 0.264, 0.0, 0.0 ],    //
  //   [ 0.2522, 0.0, 0.0 ],   //
  //   [ 0.0678, 0.0, 0.0 ],   //
  //   [ 0.0, 0.0, 0.0 ],      //
  //   [ 0.0, 0.029, 0.0 ],    //
  //   [ 0.0, 0.0, 0.0 ],      //
  //   [ 0.1561, 0.0, 0.0 ]    //
  // ];
  // double h[24] = {
  //   0.0, 0.0,  1.0,   // joint_0
  //   0.0, 1.0,  0.0,   // joint_1
  //   0.0, -1.0, 0.0,   // joint_2
  //   0.0, -1.0, 0.0,   // joint_3
  //   0.0, 0.0,  -1.0,  // joint_4
  //   0.0, 1.0,  0.0,   // joint_5
  //   0.0, 0.0,  1.0,   // right_gripper
  //   0.0, 0.0,  1.0    // left_gripper
  // };
  // double p[27] = {
  //   0.0,     0.0,     0.0,     // base -> link_1
  //   0.02,    0.0,     0.1035,  // link_1 -> link_2
  //   0.264,   0.0,     0.0,     // link_2 -> link_3
  //   0.2522,  0.0,     0.0,     // link_3 -> link_4
  //   0.06775, 0.0,     0.0,     // link_4 -> link_5
  //   0.0,     0.0,     0.0,     // link_5 -> link_6 (flange)
  //   0.0,     0.02895, 0.0,     // link_6 -> right_gripper
  //   0.0,     0.0,     0.0,     // link_6 -> left_gripper
  //   0.15606, 0.0,     0.0      // link_6 -> tool (default)
  // };
  // double h[24] = {
  //   0.0, 0.0,  1.0,   // joint_0
  //   0.0, 1.0,  0.0,   // joint_1
  //   0.0, -1.0, 0.0,   // joint_2
  //   0.0, -1.0, 0.0,   // joint_3
  //   0.0, 0.0,  -1.0,  // joint_4
  //   1.0, 0.0,  0.0,   // joint_5
  //   0.0, -1.0, 0.0,   // right_gripper
  //   0.0, 1.0,  0.0    // left_gripper
  // };
  // double p[27] = {
  //   0.0,     0.0,    0.0,      // base -> link_1
  //   0.02,    0.0,    0.04625,  // link_1 -> link_2
  //   -0.264,  0.0,    0.0,      // link_2 -> link_3
  //   0.245,   0.0,    0.06,     // link_3 -> link_4
  //   0.06775, 0.0,    0.0455,   // link_4 -> link_5
  //   0.02895, 0.0,    -0.0455,  // link_5 -> link_6 (flange)
  //   0.0865,  -0.023, 0.0,      // link_6 -> right_gripper
  //   0.0865,  0.023,  0.0,      // link_6 -> left_gripper
  //   0.15606, 0.0,    0.0       // link_6 -> tool (default)
  // };
  double h[18] = {
    0.0, 0.0,  1.0,   // joint_0
    0.0, 1.0,  0.0,   // joint_1
    0.0, -1.0, 0.0,   // joint_2
    0.0, -1.0, 0.0,   // joint_3
    0.0, 0.0,  -1.0,  // joint_4
    1.0, 0.0,  0.0    // joint_5
  };

  ik::Robot robot = ik::Robot::three_parallel_two_intersecting(h, p);
  // ik::Robot robot = ik::Robot::three_parallel(h, p);

  std::array<double, 9> R_mes;
  std::array<double, 3> p_mes;
  robot.fk(q_des, R_mes, p_mes);
  std::cout << "Measured Rotation Matrix: " << std::endl;
  for (std::size_t i = 0; i < 3; i++)
  {
    for (std::size_t j = 0; j < 3; j++)
      std::cout << R_mes[i * 3 + j] << " ";
    std::cout << std::endl;
  }
  std::cout << "Measured Position Vector: " << std::endl;
  for (std::size_t i = 0; i < 3; i++)
    std::cout << p_mes[i] << " ";
  std::cout << std::endl;

  // double R_des[9] = { 1.0, 0.0, 0.0,    //
  //                     0.0, 1.0, 0.0,    //
  //                     0.0, 0.0, 1.0 };  //
  // double p_des[3] = { 0.2, 0.0, 0.4 };

  // std::vector<ik_geo::Solution> solutions;
  // robot.ik(R_des, p_des, solutions);

  // for (auto & sol : solutions)
  // {
  //   std::cout << "Solution: ";
  //   for (std::size_t i = 0; i < 6; i++)
  //     std::cout << sol.q[i] << " ";

  //   std::array<double, 9> R;
  //   std::array<double, 3> p;
  //   robot.fk(sol.q, R, p);
  //   std::cout << "Is LS: " << (sol.is_ls ? "True" : "False") << std::endl;
  //   std::cout << "Rotation Matrix: " << std::endl;
  //   for (std::size_t i = 0; i < 3; i++)
  //   {
  //     for (std::size_t j = 0; j < 3; j++)
  //       std::cout << R[i * 3 + j] << " ";
  //     std::cout << std::endl;
  //   }
  //   std::cout << "Position Vector: " << std::endl;
  //   for (std::size_t i = 0; i < 3; i++)
  //     std::cout << p[i] << " ";
  //   std::cout << std::endl;
  // }

  return 0;
}