#pragma once

#include <cmath>
#include <iostream>
#include <type_traits>

#include <Eigen/Dense>

namespace orientation_tools
{
template <typename T>
Eigen::Matrix<T, 3, 3> quaternion_to_rotation(const Eigen::Quaternion<T> & q)
{
  Eigen::Quaternion<T> q_normal = q.normalized();
  T x = q_normal.x();
  T y = q_normal.y();
  T z = q_normal.z();
  T w = q_normal.w();

  T xx = x * x, yy = y * y, zz = z * z;
  T xy = x * y, yz = y * z, zx = z * x;
  T wx = w * x, wy = w * y, wz = w * z;

  Eigen::Matrix<T, 3, 3> R;

  R << 1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (zx + wy),  //
    2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),     //
    2 * (zx - wy), 2 * (yz + wx), 1 - 2 * (xx + yy);

  return R;
}

template <typename T1, typename T2>
Eigen::Quaternion<T1> quaternion_derivative(const Eigen::Quaternion<T1> & q,
                                            const Eigen::Matrix<T2, 3, 1> & omega)
{
  Eigen::Quaternion<T1> q_normal = q.normalized();
  T1 x = q_normal.x();
  T1 y = q_normal.y();
  T1 z = q_normal.z();
  T1 w = q_normal.w();

  Eigen::Matrix<T1, 4, 4> Q;
  Q << w, -x, -y, -z,  //
    x, w, -z, y,       //
    y, z, w, -x,       //
    z, -y, x, w;

  /* transform angular velocity from {W} to {B} */
  // ! CAUTION: omega should be represented in body frame to obtain quaternion derivative
  Eigen::Matrix<T1, 3, 3> R_wb = quaternion_to_rotation(q);    // Rotation Matrix of {B} w.r.t {W}
  Eigen::Matrix<T2, 3, 1> omega_b = R_wb.transpose() * omega;  // body frame angular velocity

  T2 w_x = omega_b(0);
  T2 w_y = omega_b(1);
  T2 w_z = omega_b(2);

  Eigen::Matrix<T2, 4, 1> omega_b_vec(0.0, w_x, w_y, w_z);
  Eigen::Matrix<T1, 4, 1> q_dot = 0.5 * Q * omega_b_vec;

  Eigen::Quaternion<T1> dq;
  dq.coeffs() << q_dot[1], q_dot[2], q_dot[3], q_dot[0];  // x, y, z, w
  // dq.x() = q_dot(1);
  // dq.y() = q_dot(2);
  // dq.z() = q_dot(3);
  // dq.w() = q_dot(0);

  return dq;
}

template <typename T1, typename T2, typename T3>
Eigen::Quaternion<T1> get_new_quaternion(const Eigen::Quaternion<T1> & q,
                                         const Eigen::Matrix<T2, 3, 1> & omega, const T3 & dt)
{
  Eigen::Quaternion<T1> dq = quaternion_derivative(q, omega);

  Eigen::Quaternion<T1> q_new;
  q_new.coeffs() = q.coeffs() + dq.coeffs() * dt;
  q_new.normalize();

  return q_new;
}

}  // namespace orientation_tools