#include "exoskeleton/exo_gravity_pd_controller.hpp"
#include "kdl_parser/kdl_parser.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace exo_gravity_pd_controller
{
controller_interface::CallbackReturn ExoGravityPDController::on_init()
{
  auto_declare<std::vector<std::string>>("joints", {});
  auto_declare<std::string>("base_link", "root");
  auto_declare<std::string>("tip_link", "link_w");
  auto_declare<std::string>("urdf_path", "");
  auto_declare<std::vector<double>>("kp", {0.0, 0.0, 0.0, 0.0, 0.0});
  auto_declare<std::vector<double>>("kd", {0.0, 0.0, 0.0, 0.0, 0.0});
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn ExoGravityPDController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  joint_names_ = get_node()->get_parameter("joints").as_string_array();
  kp_ = get_node()->get_parameter("kp").as_double_array();
  kd_ = get_node()->get_parameter("kd").as_double_array();
  std::string base_link = get_node()->get_parameter("base_link").as_string();
  std::string tip_link = get_node()->get_parameter("tip_link").as_string();
  std::string urdf_path = get_node()->get_parameter("urdf_path").as_string();

  KDL::Tree kdl_tree;
  if (!kdl_parser::treeFromFile(urdf_path, kdl_tree)) {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to parse URDF file: %s", urdf_path.c_str());
    return controller_interface::CallbackReturn::ERROR;
  }

  if (!kdl_tree.getChain(base_link, tip_link, kdl_chain_)) {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to extract KDL chain from '%s' to '%s'.",
                 base_link.c_str(), tip_link.c_str());
    return controller_interface::CallbackReturn::ERROR;
  }

  kdl_joint_map_.assign(joint_names_.size(), -1);
  int kdl_q_idx = 0;
  for (unsigned int i = 0; i < kdl_chain_.getNrOfSegments(); ++i) {
    const KDL::Joint & jnt = kdl_chain_.getSegment(i).getJoint();
    if (jnt.getType() != KDL::Joint::None) {
      for (size_t j = 0; j < joint_names_.size(); ++j) {
        if (joint_names_[j] == jnt.getName()) {
          kdl_joint_map_[j] = kdl_q_idx;
        }
      }
      kdl_q_idx++;
    }
  }

  q_kdl_.resize(kdl_chain_.getNrOfJoints());
  gravity_torques_.resize(kdl_chain_.getNrOfJoints());
  q_desired_.assign(joint_names_.size(), 0.0);

  dyn_param_solver_ = std::make_unique<KDL::ChainDynParam>(kdl_chain_, KDL::Vector(0.0, 0.0, -9.81));

  cmd_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
    "~/commands", 10,
    [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
      if (msg->data.size() == q_desired_.size()) {
        q_desired_ = msg->data;
      }
    });

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn ExoGravityPDController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    q_desired_[i] = state_interfaces_[2 * i].get_value();
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration ExoGravityPDController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : joint_names_) {
    config.names.push_back(joint + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration ExoGravityPDController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : joint_names_) {
    config.names.push_back(joint + "/position");
    config.names.push_back(joint + "/velocity");
  }
  return config;
}

controller_interface::return_type ExoGravityPDController::update(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    if (kdl_joint_map_[i] >= 0) {
      q_kdl_(kdl_joint_map_[i]) = state_interfaces_[2 * i].get_value();
    }
  }

  dyn_param_solver_->JntToGravity(q_kdl_, gravity_torques_);

  for (size_t i = 0; i < joint_names_.size(); ++i) {
    double q = state_interfaces_[2 * i].get_value();
    double dq = state_interfaces_[2 * i + 1].get_value();
    double tau_g = (kdl_joint_map_[i] >= 0) ? gravity_torques_(kdl_joint_map_[i]) : 0.0;

    double tau_cmd = kp_[i] * (q_desired_[i] - q) - kd_[i] * dq + tau_g;
    command_interfaces_[i].set_value(tau_cmd);
  }

  return controller_interface::return_type::OK;
}
}  // namespace exo_gravity_pd_controller

PLUGINLIB_EXPORT_CLASS(
  exo_gravity_pd_controller::ExoGravityPDController,
  controller_interface::ControllerInterface)
