#include "mobile_aloha_mujoco.hpp"

#include <cmath>

namespace mju = ::mujoco::sample_util;
using namespace std;

using Seconds = std::chrono::duration<double>;

using namespace mobile_aloha;

// Static instance pointer definition
MobileAlohaMujoco * MobileAlohaMujoco::instance_ = nullptr;

MobileAlohaMujoco::MobileAlohaMujoco(mj::Simulate * sim, const double Hz)
  : Node("mobile_aloha_mujoco"), sim_(sim), loop_rate_(Hz)
{
  instance_ = this;  // set static instance pointer

  // * Initialize simulation UI
  sim_->ui0_enable = false;        // left UI is disabled (TAB)
  sim_->ui1_enable = false;        // right UI <is disabled (Shift + TAB)
  sim_->pending_.load_key = true;  // load key frame

  // sim_->run = false;

  // * Define Subscriber
  const auto qos_action = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  sub_action_ = this->create_subscription<sensor_msgs::msg::JointState>(
    "mobile_aloha/action", qos_action,
    std::bind(&MobileAlohaMujoco::subscribe_action, this, std::placeholders::_1));
  action_.resize(kActionDim);
  mj_action_.resize(kMujocoDim);

  // * Define Publisher
  const auto qos_obs = rclcpp::QoS(rclcpp::KeepLast(10), rmw_qos_profile_sensor_data);
  pub_observation_ =
    this->create_publisher<sensor_msgs::msg::JointState>("mobile_aloha/observation", qos_obs);
  msg_observation_.name.resize(kActionDim);
  msg_observation_.position.resize(kActionDim);
  msg_observation_.velocity.resize(kActionDim);
  msg_observation_.effort.resize(kActionDim);
  obs_.resize(kActionDim);
  mj_obs_.resize(kMujocoDim);

  // * Define Camera Image Publishers (50Hz, published from spinnerLoop)
  const auto qos_cam = rclcpp::QoS(rclcpp::KeepLast(1), rmw_qos_profile_sensor_data);
  for (const auto & name : camera_names_)
  {
    pub_camera_images_.push_back(
      this->create_publisher<sensor_msgs::msg::Image>("mobile_aloha/camera/" + name, qos_cam));
  }
  sim_->InitCameraBuffers(camera_names_.size(), camera_width_, camera_height_);

  RCLCPP_INFO(this->get_logger(), "MobileAlohaMujoco initialized");
}

void MobileAlohaMujoco::spinnerLoop()
{
  int camera_counter = 0;
  while (rclcpp::ok())
  {
    rclcpp::spin_some(this->shared_from_this());
    this->unwrap_action();

    this->wrap_observation();
    this->publish_observation();

    // Camera images at ~50Hz (every 10th iteration of 500Hz loop)
    if (++camera_counter >= 10)
    {
      camera_counter = 0;
      this->publishCameraImages();
    }

    loop_rate_.sleep();
  }
}

void MobileAlohaMujoco::subscribe_action(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  if (msg->position.size() != kActionDim || msg->velocity.size() != kActionDim)
  {
    RCLCPP_ERROR(this->get_logger(), "Invalid number of actions in command message");
    return;
  }

  double alpha = 0.5;
  for (int i = 0; i < kActionDim; ++i)
  {
    action_[i] = msg->position[i];
    // action_[i] = alpha * action_[i] + (1 - alpha) * mj_action_[i];
  }
}

void MobileAlohaMujoco::unwrap_action()
{
  // base command (vx, vy, wz) in world frame using measured yaw
  // theta_base_des_ += action_[1] * dt_;
  // mj_action_[0] = action_[0] * std::cos(theta_base_des_);
  // mj_action_[1] = action_[0] * std::sin(theta_base_des_);
  mj_action_[0] = action_[0] * std::cos(theta_base_mes_);
  mj_action_[1] = action_[0] * std::sin(theta_base_mes_);
  mj_action_[2] = action_[1];

  // left wxai arm command
  for (int i = 0; i < 6; ++i)
    mj_action_[i + 3] = action_[i + 2];

  // left gripper command
  // mj_action_[9] = mj_action_[10] = this->unnormalize_gripper(action_[8]);
  mj_action_[9] = mj_action_[10] = action_[8];

  // right wxai arm command
  for (int i = 0; i < 6; ++i)
    mj_action_[i + 11] = action_[i + 9];

  // right gripper command
  // mj_action_[17] = mj_action_[18] = this->unnormalize_gripper(action_[15]);
  mj_action_[17] = mj_action_[18] = action_[15];
}

double MobileAlohaMujoco::unnormalize_gripper(const double position)
{
  return position * (kGripperPositionOpen - kGripperPositionClose) + kGripperPositionClose;
}

void MobileAlohaMujoco::publish_observation()
{
  msg_observation_.header.stamp = this->now();
  // ! base observation is also published as position for convenience
  for (int i = 0; i < kActionDim; ++i)
    msg_observation_.position[i] = obs_[i];

  pub_observation_->publish(msg_observation_);
}

void MobileAlohaMujoco::wrap_observation()
{
  // base observation (v, w) in base frame
  // obs_[0] = mj_obs_[0] * std::asin(theta_base_mes_);
  obs_[0] = mj_obs_[0] * std::cos(theta_base_mes_) + mj_obs_[1] * std::sin(theta_base_mes_);
  obs_[1] = mj_obs_[2];

  // left wxai arm observation
  for (int i = 0; i < 6; ++i)
    obs_[i + 2] = mj_obs_[i + 3];

  // left gripper observation
  obs_[8] = this->normalize_gripper(mj_obs_[9]);

  // right wxai arm observation
  for (int i = 0; i < 6; ++i)
    obs_[i + 9] = mj_obs_[i + 11];

  // right gripper observation
  obs_[15] = this->normalize_gripper(mj_obs_[17]);
}

double MobileAlohaMujoco::normalize_gripper(const double position)
{
  return (position - kGripperPositionClose) / (kGripperPositionOpen - kGripperPositionClose);
}

//* ----- Camera Image Publishing -------------------------------------------------------------------

void MobileAlohaMujoco::publishCameraImages()
{
  for (size_t i = 0; i < camera_names_.size(); ++i)
  {
    if (i >= sim_->camera_image_buffers_.size())
      break;

    sensor_msgs::msg::Image msg;
    {
      std::lock_guard<std::mutex> lock(sim_->camera_image_mtx_);
      auto & buf = sim_->camera_image_buffers_[i];
      if (!buf.ready)
        continue;

      msg.data.assign(buf.rgb.begin(), buf.rgb.end());
      msg.height = buf.height;
      msg.width = buf.width;
      buf.ready = false;
    }

    msg.header.stamp = this->now();
    msg.header.frame_id = camera_names_[i];
    msg.encoding = "rgb8";
    msg.is_bigendian = 0;
    msg.step = msg.width * 3;

    pub_camera_images_[i]->publish(msg);
  }
}

//* ----- MuJoCo Interface -------------------------------------------------------------------------

void MobileAlohaMujoco::write()
{
  const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);

  for (int i = 0; i < kMujocoDim; ++i)
    d_->ctrl[i] = mj_action_[i];
}

void MobileAlohaMujoco::read()
{
  const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);

  for (int i = 0; i < kBaseMujocoDim; ++i)
    mj_obs_[i] = d_->qvel[i];
  theta_base_mes_ = d_->qpos[2];

  for (int i = kBaseMujocoDim; i < kMujocoDim; ++i)
    mj_obs_[i] = d_->qpos[i];

  // Debug: Print sensor data (safely within mutex lock)
  // cout << d_->sensordata[0] - 0.337 << ", " << d_->sensordata[1] - 0.3245 << ", "
  //      << d_->sensordata[2] - 1.04316 << endl;
  // static int debug_counter = 0;
  // if (m_->nsensor > 0 && debug_counter++ % 100 == 0)
  // {
  //   int n_sensors = std::min(3, m_->nsensor);
  //   cout << "MuJoCo sensors (" << m_->nsensor << " total): ";
  //   for (int i = 0; i < n_sensors; ++i)
  //     cout << d_->sensordata[i] << (i < n_sensors - 1 ? ", " : "");
  //   cout << endl;
  // }
}

void MobileAlohaMujoco::controlCallback(const mjModel * m, mjData * d)
{
  if (instance_)
  {
    instance_->write();
    instance_->read();
  }
}

mjModel * MobileAlohaMujoco::loadModel(const char * file)
{
  char filename[mj::Simulate::kMaxFilenameLength];
  mju::strcpy_arr(filename, file);  // this copy is needed so that mju::strlen call below compiles
  RCLCPP_INFO(this->get_logger(), "Load model from: %s\n", filename);

  if (!filename[0])  // make sure filename is not empty
    return nullptr;

  // load and compile
  const int error_length = 1024;  // load error string length
  char loadError[error_length] = "";
  mjModel * mnew = 0;
  if (mju::strlen_arr(filename) > 4 &&
      !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                    mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
  {
    mnew = mj_loadModel(filename, nullptr);
    if (!mnew)
      mju::strcpy_arr(loadError, "could not load binary model");
  }
  else
  {
    mnew = mj_loadXML(filename, nullptr, loadError, error_length);

    if (loadError[0])
    {  // remove trailing newline character from loadError
      int error_length = mju::strlen_arr(loadError);
      if (loadError[error_length - 1] == '\n')
        loadError[error_length - 1] = '\0';
    }
  }

  mju::strcpy_arr(sim_->load_error, loadError);

  if (!mnew)
  {
    std::printf("%s\n", loadError);
    return nullptr;
  }

  // compiler warning: print and pause
  if (loadError[0])
  {  // mj_forward() below will print the warning message
    std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
    sim_->run = 0;
  }

  return mnew;
}

void MobileAlohaMujoco::physicsThread(const char * filename)
{
  if (filename != nullptr)
  {
    sim_->LoadMessage(filename);
    m_ = this->loadModel(filename);
    if (m_)
    {
      const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);
      d_ = mj_makeData(m_);
    }

    if (d_)
    {
      sim_->Load(m_, d_, filename);

      const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);
      mj_forward(m_, d_);
    }
    else
    {
      sim_->LoadMessageClear();
    }
  }
  mjcb_control = &MobileAlohaMujoco::controlCallback;
  this->physicsLoop();

  mj_deleteData(d_);
  mj_deleteModel(m_);
}

void MobileAlohaMujoco::physicsLoop()
{
  // cpu-sim_ syncronization point
  std::chrono::time_point<mj::Simulate::Clock> syncCPU;
  mjtNum syncSim = 0;

  const double sync_misalign = 0.1;  // maximum mis-alignment before re-sync (simulation seconds)
  const double sim_refresh_fraction = 0.7;  // fraction of refresh available for simulation

  while (!sim_->exitrequest.load())
  {
    const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);

    if (m_)
    {  // run only if model is present
      if (sim_->run)
      {
        bool stepped = false;

        const auto startCPU = mj::Simulate::Clock::now();  // record cpu time at start of iteration
        const auto elapsedCPU = startCPU - syncCPU;        // elapsed CPU  since last sync
        double elapsedSim = d_->time - syncSim;            // simulation time since last sync

        // requested slow-down factor
        double slowdown = 100 / sim_->percentRealTime[sim_->real_time_index];

        // misalignment condition: distance from target sim_ time is bigger than syncmisalign
        bool misaligned =
          mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > sync_misalign;

        if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
            misaligned || sim_->speed_changed)
        {  // out-of-sync (for any reason): reset sync times, step
          // re-sync
          syncCPU = startCPU;
          syncSim = d_->time;
          sim_->speed_changed = false;

          // run single step, let next iteration deal with timing
          mj_step(m_, d_);
          stepped = true;
        }
        else  // in-sync: step until ahead of cpu
        {
          bool measured = false;
          mjtNum prevSim = d_->time;

          double refreshTime = sim_refresh_fraction / sim_->refresh_rate;

          while (Seconds((d_->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                 mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
          {  // step while sim_ lags behind cpu and within refreshTime
            if (!measured && elapsedSim)
            {  // measure slowdown before first step
              sim_->measured_slowdown =
                std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
              measured = true;
            }

            mj_step(m_, d_);
            stepped = true;

            if (d_->time < prevSim)  // break if reset
              break;
          }
        }

        if (stepped)  // save current state to history buffer
          sim_->AddToHistory();
      }
      else  // paused
      {     // run mj_forward, to update rendering and joint sliders
        mj_forward(m_, d_);
        sim_->speed_changed = true;
      }
    }
  }
}

//* ----- Camera Rendering -----------------------------------------------------------------------

void MobileAlohaMujoco::renderCameraViewports(mjvScene * scene, mjrContext * context)
{
  if (!m_ || !d_ || !scene || !context)
    return;

  const std::unique_lock<std::recursive_mutex> lock(sim_->mtx);

  // sim_->cam.type = mjCAMERA_TRACKING;
  // sim_->cam.trackbodyid = mj_name2id(m_, mjOBJ_BODY, "mobile_base");

  // // Set lookat point to be in front of mobile_base (along x-axis)
  // int base_body_id = sim_->cam.trackbodyid;
  // if (base_body_id >= 0)
  // {
  //   // Get mobile_base position
  //   mjtNum * base_pos = d_->xpos + 3 * base_body_id;

  //   // Get mobile_base rotation matrix to find forward direction
  //   mjtNum * base_rot = d_->xmat + 9 * base_body_id;

  //   // Forward direction is the first column of rotation matrix (x-axis in body frame)
  //   mjtNum forward_offset = 1.0;  // 1 meter in front
  //   sim_->cam.lookat[0] = base_pos[0] + base_rot[0] * forward_offset;
  //   sim_->cam.lookat[1] = base_pos[1] + base_rot[3] * forward_offset;
  //   sim_->cam.lookat[2] = base_pos[2] + base_rot[6] * forward_offset;
  //   sim_->cam.azimuth = d_->qpos[2];
  // }

  // Get main viewport dimensions from sim
  int viewport_width = sim_->scn.camera[0].frustum_far;    // placeholder, need actual viewport
  int viewport_height = sim_->scn.camera[0].frustum_near;  // placeholder

  // Create cameras and viewports for each camera view
  for (size_t i = 0; i < camera_names_.size(); ++i)
  {
    // Find camera ID by name
    int cam_id = mj_name2id(m_, mjOBJ_CAMERA, camera_names_[i].c_str());
    if (cam_id < 0)
    {
      RCLCPP_WARN_ONCE(this->get_logger(), "Camera '%s' not found in model",
                       camera_names_[i].c_str());
      continue;
    }

    // Calculate viewport position (stack vertically from top)
    int xpos = 0;
    int camera_gap = 0;
    int ypos = viewport_height - (i + 1) * (camera_height_ + camera_gap);

    // Create viewport for this camera
    mjrRect viewport_cam;
    viewport_cam.left = xpos;
    viewport_cam.bottom = ypos;
    viewport_cam.width = camera_width_;
    viewport_cam.height = camera_height_;

    // Create camera object
    mjvCamera cam_obj;
    cam_obj.type = mjCAMERA_FIXED;
    cam_obj.fixedcamid = cam_id;

    // Update scene for this camera
    mjv_updateScene(m_, d_, &sim_->opt, nullptr, &cam_obj, mjCAT_ALL, scene);

    // Render to viewport
    mjr_render(viewport_cam, scene, context);
  }
}
