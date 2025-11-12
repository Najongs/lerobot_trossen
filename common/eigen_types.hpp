#pragma once

#include <Eigen/Dense>

template <typename T>
using Vec2 = Eigen::Matrix<T, 2, 1>;

template <typename T>
using Vec3 = Eigen::Matrix<T, 3, 1>;

template <typename T>
using Vec6 = Eigen::Matrix<T, 6, 1>;

template <typename T>
using Vec8 = Eigen::Matrix<T, 8, 1>;

template <typename T>
using Vec16 = Eigen::Matrix<T, 16, 1>;

template <typename T>
using Vec19 = Eigen::Matrix<T, 19, 1>;

template <typename T>
using Mat6 = Eigen::Matrix<T, 6, 6>;

template <typename T>
using Mat68 = Eigen::Matrix<T, 6, 8>;
