#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>   
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <string>
#include <vector>

#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <ompl/geometric/PathSimplifier.h>

#include "panda_interfaces/srv/collision_check.hpp"

#include "panda_planner/Eigen/Dense"
#include "panda_planner/Eigen/Geometry"

#include "panda_planner/franka_ik_He.hpp"
#include "panda_interfaces/srv/plan_motion.hpp"

constexpr double HAND_OFFSET = -0.107;
constexpr double OMPL_PLANNING_TIME = 10.0;
constexpr double JOINT_LIMIT_WARNING_DISTANCE = 0.1;

// How much farther the joint-limit safety margin is allowed to push the arm
// before it counts as a branch jump rather than a nearby posture.
//
// The IK solver prefers solutions that keep every joint at least
// JOINT_LIMIT_WARNING_DISTANCE away from its limit. That is a soft preference,
// but it was being applied unconditionally: when the nearby solution sat
// slightly inside the margin, the solver would happily pick a completely
// different arm posture that reaches the same pose from the other side.
//
// Measured on the LOWER-after-UPPER grasp (target 0.12 m in front of the arm):
//   closest in-limit solution   0.83 rad   (q5 0.057 rad from its limit)
//   closest margin solution     6.32 rad   (q5 0.100 rad from its limit)
// The 6.32 rad solution was chosen, so the arm swung its elbow and wrist right
// around instead of moving forward - the "wandering" the operator sees.
//
// A ratio of 2.0 keeps the margin preference in normal cases (where the margin
// solution IS the closest, ratio 1.0) and drops it when honouring the margin
// would cost more than twice the joint travel.
constexpr double MAX_MARGIN_PENALTY_RATIO = 2.0;

// Largest single-joint change a grasp may demand before it counts as a branch
// jump rather than a nearby posture.
//
// MAX_MARGIN_PENALTY_RATIO only compares the margin solution against the
// closest in-limit solution, so it is blind when there is exactly ONE in-limit
// solution: the ratio is 1.0 and nothing fires. That is precisely the case at
// the edge of the arm's reach.
//
// Measured on the LOWER -> UPPER re-grasp (cube already placed, so the grasp
// target sits at y = 0.104, deeper than the first grasp at y = -0.08):
//
//   grasp depth y   in-limit solutions   nearest solution
//     0.000                6                0.099 rad
//     0.020                4                0.227 rad
//     0.050                4                0.454 rad
//     0.080                2                0.763 rad   (q2 0.050 rad from limit)
//     0.104                1                5.764 rad   (near branch GONE)
//
// Between y = 0.080 and y = 0.104 the near branch disappears because q2 would
// have to exceed its 1.6728 rad upper limit - the arm is at full stretch. Only
// the elbow-down branch survives, and it sits at q5 = +2.723 instead of
// -2.703: a 5.41 rad (~310 degree) swing on q5. The operator sees the wrist
// spin almost a full turn instead of the arm moving forward.
//
// No amount of trajectory smoothing makes that safe - it sweeps the wrist
// through the drawer. The pose is simply not reachable in the current branch,
// so the honest response is to refuse it and say why.
//
// The threshold has to clear legitimate long moves. The initial SETUP from the
// robot's home pose moves q5 by 2.374 rad, so anything at or below that must
// pass. 3.0 rad (~172 degrees) sits above every legitimate move measured in
// this workspace and below the 5.41 rad flip, so it only catches a genuine
// near-full-turn wrist inversion.
constexpr double MAX_SINGLE_JOINT_JUMP = 3.0;  // rad

// Trajectory timing.
//
// OMPL returns a geometric path: waypoints with no notion of how fast to move
// between them. The previous code stamped them 0.1 s apart regardless of the
// distance involved, so a 3.04 rad path and a 0.52 rad path both claimed to
// take 0.1 s. The simulator interpolates against those stamps, so it was told
// to cover the entire path in 0.1 s. It cannot - the joint position controller
// clips each step to +-0.1 rad - so the arm simply ran at the clip limit and
// the trajectory finished long before its nominal duration.
//
// Instead the path is resampled at a fixed period and each sample is given a
// timestamp from a raised-cosine (smoothstep) time scaling, sized so that no
// joint exceeds MAX_JOINT_VELOCITY. The scaling has zero velocity at both ends,
// which matters for the grasp: the arm must be stationary when it arrives.
//
// The duration must bound ACCELERATION as well as velocity. Sizing it from
// velocity alone (T = L*pi/(2V)) makes the demanded acceleration
// a_peak = 2*V^2/L, which explodes on short paths: a 0.39 rad GRASP asks for
// 1.27 rad/s^2. The arm cannot deliver that, so it falls behind the reference,
// the trajectory ends while the arm is still moving, and the target freezes -
// the arm then has to decelerate hard and creep the rest of the way under
// P-control. Measured over 3 identical runs, every motion was two-phase:
//
//   motion     planned   executed   creep    cmd V   actual V   ratio
//   SETUP        7.46 s    21.8 s   14.4 s    0.500     0.451    0.90
//   GRASP        1.24 s    12.4 s   11.2 s    0.500     0.227    0.45
//   PRE_PLACE    3.15 s    15.9 s   12.8 s    0.500     0.365    0.73
//   PLACE        1.99 s    12.2 s   10.2 s    0.499     0.298    0.60
//   RETREAT      2.22 s    12.5 s   10.3 s    0.500     0.315    0.63
//   IDLE         2.34 s    13.2 s   10.9 s    0.500     0.323    0.65
//
// SETUP tracks well because it is a long path (2.37 rad, a_peak 0.21); GRASP
// is the worst because it is short (0.39 rad, a_peak 1.27). Bounding the
// acceleration makes the reference something the arm can actually follow, so
// each motion becomes one smooth pass instead of fast-then-crawl.
//
// For the raised cosine, peak acceleration is a_peak = L*pi^2/(2*T^2), so
// requiring a_peak <= MAX_JOINT_ACCELERATION gives T >= sqrt(L*pi^2/(2*a_max)).
// MAX_JOINT_ACCELERATION is set just under what the arm demonstrably delivers
// (0.34 rad/s^2 measured at the controller's kp=500, damping_ratio=1), so the
// reference stays inside the arm's capability instead of outrunning it.
constexpr double MAX_JOINT_VELOCITY = 0.5;        // rad/s, per joint
constexpr double MAX_JOINT_ACCELERATION = 0.3;    // rad/s^2, per joint
constexpr double MIN_TRAJECTORY_DURATION = 1.0;   // s
constexpr double TRAJECTORY_SAMPLE_PERIOD = 0.05; // s

static constexpr double PANDA_BASE_X = 0.0;
static constexpr double PANDA_BASE_Y = -0.65;
static constexpr double PANDA_BASE_Z = 0.912;

static constexpr double PANDA_BASE_QW = 0.70710678;
static constexpr double PANDA_BASE_QX = 0.0;
static constexpr double PANDA_BASE_QY = 0.0;
static constexpr double PANDA_BASE_QZ = 0.70710678;

static constexpr std::array<double, 7> PANDA_JOINT_LIMITS_LOW = {
    -2.7473, -1.6728, -2.7473, -2.9218, -2.7473, -0.0775, -2.7473
};

static constexpr std::array<double, 7> PANDA_JOINT_LIMITS_HIGH = {
    2.7473, 1.6728, 2.7473, -0.2198, 2.7473, 3.6025, 2.7473
};

static constexpr std::array<const char*, 7> PANDA_JOINT_NAMES = {
    "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
    "panda_joint5", "panda_joint6", "panda_joint7"
};

Eigen::Isometry3d transformToPandaBase(
    const Eigen::Vector3d& position_world,
    const Eigen::Quaterniond& orientation_world,
    const Eigen::Vector3d& panda_base_position_world,
    const Eigen::Quaterniond& panda_base_orientation_world,
    double hand_offset = -0.107)
{
    // Create Panda base transformation in world frame
    Eigen::Isometry3d T_world_base =
        Eigen::Isometry3d::Identity();

    T_world_base.translation() =
        panda_base_position_world;

    T_world_base.linear() =
        panda_base_orientation_world.toRotationMatrix();

    // Create grasp transformation in world frame
    Eigen::Isometry3d T_world_grasp =
        Eigen::Isometry3d::Identity();

    T_world_grasp.translation() =
        position_world;

    T_world_grasp.linear() =
        orientation_world.toRotationMatrix();

    // WORLD -> PANDA BASE
    //
    // T_base_grasp =
    //     T_world_base.inverse()
    //     * T_world_grasp

    Eigen::Isometry3d T_base_grasp =
        T_world_base.inverse() *
        T_world_grasp;

    // ------------------------------------------------------------
    // Compensate for hand / EE offset
    //
    // Offset is along the gripper's local +Z axis.
    // col(2) expresses that axis in the Panda base frame.
    // ------------------------------------------------------------

    Eigen::Vector3d gripper_z_base =
        T_base_grasp.linear().col(2);

    T_base_grasp.translation() -=
        hand_offset * gripper_z_base;

    return T_base_grasp;
}


// ============================================================
// Convert Eigen transformation to IK array
// ============================================================

std::array<double, 16> toIKMatrix(
    const Eigen::Isometry3d& T)
{
    std::array<double, 16> result;

    // IK solver expects column-major order
    for (int col = 0; col < 4; ++col)
    {
        for (int row = 0; row < 4; ++row)
        {
            result[col * 4 + row] =
                T.matrix()(row, col);
        }
    }

    return result;
}

bool isWithinJointLimits(const std::array<double, 7>& q)
{
    for (std::size_t i = 0; i < 7; ++i)
    {
        if (q[i] < PANDA_JOINT_LIMITS_LOW[i] || q[i] > PANDA_JOINT_LIMITS_HIGH[i])
        {
            return false;
        }
    }
    return true;
}

// Why an IK request failed. The caller needs to tell these apart: a pose that
// is merely out of reach can be retried from a different height, whereas a
// branch jump means the pose is reachable only by swinging a joint through a
// huge arc, which no retry at the same height will fix.
enum class IkResult
{
    Success,
    NoSolution,     // no in-limit solution at all
    BranchJump      // a solution exists, but only via a wild single-joint swing
};

IkResult solvePandaIK(
    const Eigen::Isometry3d& T_base_grasp,
    const std::array<double, 7>& q_actual,
    std::vector<std::array<double, 7>>& q_solution)
{
    q_solution.clear();

    std::array<double, 16> O_T_EE =
        toIKMatrix(T_base_grasp);

    bool found_in_limit_solution = false;
    bool found_margin_solution = false;
    double closest_in_limit_distance = std::numeric_limits<double>::infinity();
    double smallest_distance = std::numeric_limits<double>::infinity();
    double selected_minimum_limit_distance = std::numeric_limits<double>::infinity();
    std::array<double, 7> closest_solution{};
    double closest_in_limit_minimum_limit_distance = std::numeric_limits<double>::infinity();
    std::array<double, 7> closest_in_limit_solution{};

    // Search over redundant joint q7
    for (double q7 = -3.0; q7 <= 3.0; q7 += 0.25)
    {
        auto solutions = franka_IK_EE(
            O_T_EE,
            q7,
            q_actual
        );

        for (const auto& solution : solutions)
        {
            // Validate every joint explicitly before considering this IK solution.
            bool valid = true;
            bool satisfies_safety_margin = true;
            double minimum_limit_distance = std::numeric_limits<double>::infinity();
            for (std::size_t joint = 0; joint < solution.size(); ++joint)
            {
                const double q = solution[joint];
                if (std::isnan(q) || std::isinf(q) ||
                    q < PANDA_JOINT_LIMITS_LOW[joint] ||
                    q > PANDA_JOINT_LIMITS_HIGH[joint])
                {
                    valid = false;
                    break;
                }

                const double distance_to_lower = q - PANDA_JOINT_LIMITS_LOW[joint];
                const double distance_to_upper = PANDA_JOINT_LIMITS_HIGH[joint] - q;
                minimum_limit_distance = std::min(
                    minimum_limit_distance,
                    std::min(distance_to_lower, distance_to_upper));

                if (q < PANDA_JOINT_LIMITS_LOW[joint] + JOINT_LIMIT_WARNING_DISTANCE ||
                    q > PANDA_JOINT_LIMITS_HIGH[joint] - JOINT_LIMIT_WARNING_DISTANCE)
                {
                    satisfies_safety_margin = false;
                }
            }

            if (!valid)
                continue;

            double squared_distance = 0.0;
            for (std::size_t joint = 0; joint < solution.size(); ++joint)
            {
                const double joint_delta = solution[joint] - q_actual[joint];
                squared_distance += joint_delta * joint_delta;
            }

            const double distance = std::sqrt(squared_distance);
            if (distance < closest_in_limit_distance)
            {
                closest_in_limit_distance = distance;
                closest_in_limit_minimum_limit_distance = minimum_limit_distance;
                closest_in_limit_solution = solution;
                found_in_limit_solution = true;
            }

            if (satisfies_safety_margin && distance < smallest_distance)
            {
                smallest_distance = distance;
                selected_minimum_limit_distance = minimum_limit_distance;
                closest_solution = solution;
                found_margin_solution = true;
            }
        }
    }

    if (!found_in_limit_solution)
        return IkResult::NoSolution;

    const auto ik_logger = rclcpp::get_logger("panda_ik");
    if (!found_margin_solution)
    {
        closest_solution = closest_in_limit_solution;
        smallest_distance = closest_in_limit_distance;
        selected_minimum_limit_distance = closest_in_limit_minimum_limit_distance;
        RCLCPP_WARN(
            ik_logger,
            "No IK solution satisfies the %.1f rad joint-limit safety margin; "
            "falling back to the closest solution within the actual joint limits.",
            JOINT_LIMIT_WARNING_DISTANCE);
    }

    // Reject a solution that is a branch jump rather than a nearby posture.
    //
    // The joint-space distance alone cannot tell the two apart: a long move
    // legitimately costs a lot of joint travel. What distinguishes a branch
    // jump is that honouring the joint-limit safety margin costs wildly more
    // joint travel than ignoring it. Compare the chosen margin solution
    // against the closest in-limit solution.
    if (found_margin_solution && found_in_limit_solution &&
        closest_in_limit_distance > 0.0 &&
        smallest_distance > MAX_MARGIN_PENALTY_RATIO * closest_in_limit_distance)
    {
        RCLCPP_WARN(
            ik_logger,
            "Joint-limit safety margin would cost %.4f rad of joint travel "
            "against %.4f rad for the closest in-limit solution (%.1fx, limit "
            "%.1fx); using the closer solution and accepting the tighter "
            "joint-limit clearance of %.4f rad.",
            smallest_distance, closest_in_limit_distance,
            smallest_distance / closest_in_limit_distance,
            MAX_MARGIN_PENALTY_RATIO,
            closest_in_limit_minimum_limit_distance);
        closest_solution = closest_in_limit_solution;
        smallest_distance = closest_in_limit_distance;
        selected_minimum_limit_distance = closest_in_limit_minimum_limit_distance;
    }

    // Reject a solution that swings a single joint through a huge arc.
    //
    // The ratio guard above cannot see this case: when only one in-limit
    // solution exists, the margin solution IS the closest one, so the ratio is
    // 1.0 and it never fires. But "closest available" can still be a 5.4 rad
    // wrist flip, which is what the operator sees as the arm rotating almost a
    // full turn instead of moving forward.
    //
    // A grasp is a short, local move. If reaching it needs more than
    // MAX_SINGLE_JOINT_JUMP on any one joint, the pose is not reachable in the
    // current branch and executing it would sweep the wrist through the
    // cabinet. Refuse it and report which joint and by how much, so the caller
    // can tell "unreachable" apart from "planner failed".
    {
        std::size_t worst_joint = 0;
        double worst_delta = 0.0;
        for (std::size_t joint = 0; joint < closest_solution.size(); ++joint)
        {
            const double delta = std::abs(closest_solution[joint] - q_actual[joint]);
            if (delta > worst_delta)
            {
                worst_delta = delta;
                worst_joint = joint;
            }
        }

        if (worst_delta > MAX_SINGLE_JOINT_JUMP)
        {
            RCLCPP_ERROR(
                ik_logger,
                "Refusing IK solution: %s would have to move %.4f rad "
                "(limit %.1f rad) to reach this pose, and no closer in-limit "
                "solution exists. The target is outside the reachable branch - "
                "the arm is at full stretch. Solution was [%f, %f, %f, %f, %f, "
                "%f, %f].",
                PANDA_JOINT_NAMES[worst_joint], worst_delta,
                MAX_SINGLE_JOINT_JUMP,
                closest_solution[0], closest_solution[1], closest_solution[2],
                closest_solution[3], closest_solution[4], closest_solution[5],
                closest_solution[6]);
            return IkResult::BranchJump;
        }
    }

    RCLCPP_INFO(
        ik_logger,
        "Selected IK solution: [%f, %f, %f, %f, %f, %f, %f]; "
        "joint-space distance: %.6f rad; minimum joint-limit distance: %.6f rad",
        closest_solution[0], closest_solution[1], closest_solution[2], closest_solution[3],
        closest_solution[4], closest_solution[5], closest_solution[6],
        smallest_distance, selected_minimum_limit_distance);

    for (std::size_t joint = 0; joint < closest_solution.size(); ++joint)
    {
        const double distance_to_lower = closest_solution[joint] - PANDA_JOINT_LIMITS_LOW[joint];
        const double distance_to_upper = PANDA_JOINT_LIMITS_HIGH[joint] - closest_solution[joint];
        const bool near_lower_limit = distance_to_lower <= JOINT_LIMIT_WARNING_DISTANCE;
        const bool near_upper_limit = distance_to_upper <= JOINT_LIMIT_WARNING_DISTANCE;

        RCLCPP_INFO(
            ik_logger,
            "%s: q=%.6f rad, lower-distance=%.6f rad, upper-distance=%.6f rad%s%s",
            PANDA_JOINT_NAMES[joint], closest_solution[joint],
            distance_to_lower, distance_to_upper,
            near_lower_limit ? " [WITHIN 0.1 RAD OF LOWER LIMIT]" : "",
            near_upper_limit ? " [WITHIN 0.1 RAD OF UPPER LIMIT]" : "");
    }

    q_solution.push_back(closest_solution);
    return IkResult::Success;
}

class MotionPlanner : public rclcpp::Node
{
public:
    MotionPlanner() : Node("motion_planner")
    {      
        T_world_base_.setIdentity();
        T_world_base_.translation() = Eigen::Vector3d(PANDA_BASE_X, PANDA_BASE_Y, PANDA_BASE_Z);
        T_world_base_.linear() = Eigen::Quaterniond(PANDA_BASE_QW, PANDA_BASE_QX, PANDA_BASE_QY, PANDA_BASE_QZ).toRotationMatrix();

        collision_callback_group_ = this->create_callback_group(rclcpp::CallbackGroupType::Reentrant);

        joint_subscriber_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "panda_joint_states", 10, std::bind(&MotionPlanner::jointCallback, this, std::placeholders::_1));
        trajectory_publisher_ = this->create_publisher<trajectory_msgs::msg::JointTrajectory>("joint_trajectory", 10);
        collision_checker_client_ = this->create_client<panda_interfaces::srv::CollisionCheck>(
            "/collision_check",
            rmw_qos_profile_services_default,
            collision_callback_group_);
        plan_motion_server_ = this->create_service<panda_interfaces::srv::PlanMotion>(
            "/plan_motion",
            std::bind(&MotionPlanner::handlePlanMotion, this, std::placeholders::_1, std::placeholders::_2));

        current_joint_states_.fill(0.0);
        current_joint_names_.clear();
        for (const char* joint_name : PANDA_JOINT_NAMES)
        {
            current_joint_names_.emplace_back(joint_name);
        }

        collision_service_available_ = collision_checker_client_->wait_for_service(std::chrono::seconds(5));
        if (!collision_service_available_) {
            RCLCPP_ERROR(this->get_logger(), "Collision checker service '/collision_check' is unavailable during initialization.");
        } else {
            RCLCPP_INFO(this->get_logger(), "Collision checker service '/collision_check' available.");
        }
    }

    bool checkCollision(const std::array<double, 7>& q)
    {
        if (!collision_checker_client_) {
            RCLCPP_ERROR(this->get_logger(), "Collision checker service client is unavailable.");
            return false;
        }

        if (!collision_service_available_) {
            RCLCPP_ERROR(this->get_logger(), "Collision checker service '/collision_check' was not available at startup.");
            return false;
        }

        auto request = std::make_shared<panda_interfaces::srv::CollisionCheck::Request>();
        request->joint_positions.assign(q.begin(), q.end());

        auto future = collision_checker_client_->async_send_request(request);
        if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            RCLCPP_ERROR(this->get_logger(), "Collision checker service call timed out for joint configuration.");
            return false;
        }

        try {
            auto response = future.get();
            if (!response->collision_free) {
                // RCLCPP_WARN(this->get_logger(), "Collision detected for q = [%f, %f, %f, %f, %f, %f, %f]",
                //             q[0], q[1], q[2], q[3], q[4], q[5], q[6]);
                return false;
            }

            return true;
        } catch (const std::exception& ex) {
            RCLCPP_ERROR(this->get_logger(), "Collision checker service call failed: %s", ex.what());
            return false;
        }
    }

    bool planJointTrajectory(const std::array<double, 7>& q_goal, trajectory_msgs::msg::JointTrajectory& trajectory_msg)
    {
        if (!isWithinJointLimits(q_goal))
        {
            RCLCPP_ERROR(this->get_logger(), "Goal joint configuration is outside Panda limits and cannot be used by OMPL.");
            return false;
        }

        auto space = std::make_shared<ompl::base::RealVectorStateSpace>(7);
        ompl::base::RealVectorBounds bounds(7);
        for (std::size_t i = 0; i < 7; ++i)
        {
            bounds.setLow(i, PANDA_JOINT_LIMITS_LOW[i]);
            bounds.setHigh(i, PANDA_JOINT_LIMITS_HIGH[i]);
        }
        space->setBounds(bounds);

        ompl::geometric::SimpleSetup ss(space);
        ss.setStateValidityChecker([this](const ompl::base::State* state) {
            const auto* rvs = state->as<ompl::base::RealVectorStateSpace::StateType>();
            std::array<double, 7> q{};
            for (std::size_t i = 0; i < 7; ++i)
            {
                q[i] = rvs->values[i];
            }
            return this->checkCollision(q);
        });

        //Finer resolution for state validity checking to avoid missing collisions
        ss.getSpaceInformation()->setStateValidityCheckingResolution(0.01); // 1% of the space's maximum extent

        ompl::base::ScopedState<ompl::base::RealVectorStateSpace> start(space);
        for (std::size_t i = 0; i < 7; ++i)
        {
            start[i] = current_joint_states_[i];
        }

        ompl::base::ScopedState<ompl::base::RealVectorStateSpace> goal(space);
        for (std::size_t i = 0; i < 7; ++i)
        {
            goal[i] = q_goal[i];
        }

        ss.setStartAndGoalStates(start, goal);
        ss.setPlanner(std::make_shared<ompl::geometric::RRTConnect>(ss.getSpaceInformation()));

        const ompl::base::PlannerStatus status = ss.solve(OMPL_PLANNING_TIME);
        if (!status)
        {
            RCLCPP_ERROR(this->get_logger(), "OMPL planning failed to initialize for the requested goal.");
            return false;
        }

        if (!ss.haveSolutionPath())
        {
            RCLCPP_WARN(this->get_logger(), "No collision-free OMPL path found within %.1f seconds.", OMPL_PLANNING_TIME);
            return false;
        }

        ompl::geometric::PathGeometric path = ss.getSolutionPath();
        // path.interpolate();

        // Log path statistics before simplification
        size_t states_before = path.getStateCount();
        RCLCPP_INFO(this->get_logger(), "Initial path has %zu states.", states_before);

        // Simplify the path using OMPL's PathSimplifier
        ompl::geometric::PathSimplifier ps(ss.getSpaceInformation());
        ps.simplify(path, OMPL_PLANNING_TIME * 0.1);  // Use 10% of planning time for simplification

        // Log path statistics after simplification
        size_t states_after = path.getStateCount();
        double path_length = path.length();
        RCLCPP_INFO(this->get_logger(), "Simplified path has %zu states (reduced by %zu). Path length: %.4f",
                    states_after, states_before - states_after, path_length);

        trajectory_msg.header.stamp = this->now();
        trajectory_msg.header.frame_id = "world";
        trajectory_msg.joint_names = current_joint_names_;

        // Collect the geometric waypoints.
        std::vector<std::array<double, 7>> waypoints;
        waypoints.reserve(path.getStateCount());
        for (std::size_t i = 0; i < path.getStateCount(); ++i)
        {
            const auto* state = path.getState(i)->as<ompl::base::RealVectorStateSpace::StateType>();
            std::array<double, 7> q{};
            for (std::size_t j = 0; j < 7; ++j)
            {
                q[j] = state->values[j];
            }
            waypoints.push_back(q);
        }

        if (waypoints.size() < 2)
        {
            // Degenerate path: the goal is the current configuration.
            trajectory_msgs::msg::JointTrajectoryPoint point;
            point.positions.assign(7, 0.0);
            if (!waypoints.empty())
            {
                for (std::size_t j = 0; j < 7; ++j)
                {
                    point.positions[j] = waypoints.front()[j];
                }
            }
            point.velocities.assign(7, 0.0);
            point.accelerations.assign(7, 0.0);
            point.time_from_start = rclcpp::Duration::from_seconds(0.0);
            trajectory_msg.points.push_back(point);
            RCLCPP_INFO(this->get_logger(), "Path is a single configuration; emitting a stationary trajectory.");
            return true;
        }

        // Cumulative arc length along the path. The step between two waypoints
        // is the largest single-joint change, not the Euclidean norm, so that
        // bounding the arc-length rate bounds every individual joint.
        std::vector<double> arc(waypoints.size(), 0.0);
        for (std::size_t i = 1; i < waypoints.size(); ++i)
        {
            double step = 0.0;
            for (std::size_t j = 0; j < 7; ++j)
            {
                step = std::max(step, std::abs(waypoints[i][j] - waypoints[i - 1][j]));
            }
            arc[i] = arc[i - 1] + step;
        }
        const double total_length = arc.back();

        // Raised-cosine time scaling: s(t) = L/2 * (1 - cos(pi*t/T)).
        // Peak velocity is L*pi/(2T) and peak acceleration is L*pi^2/(2T^2),
        // so T must satisfy BOTH limits. Sizing from velocity alone leaves
        // short paths demanding more acceleration than the arm can deliver,
        // which is what made every motion end in a 10-14 s creep.
        constexpr double PI = 3.14159265358979323846;
        const double duration_for_velocity =
            total_length * PI / (2.0 * MAX_JOINT_VELOCITY);
        const double duration_for_acceleration =
            std::sqrt(total_length * PI * PI / (2.0 * MAX_JOINT_ACCELERATION));
        const double duration = std::max(
            {MIN_TRAJECTORY_DURATION,
             duration_for_velocity,
             duration_for_acceleration});

        const std::size_t num_samples = std::max<std::size_t>(
            2,
            static_cast<std::size_t>(std::ceil(duration / TRAJECTORY_SAMPLE_PERIOD)) + 1);
        trajectory_msg.points.resize(num_samples);

        for (std::size_t k = 0; k < num_samples; ++k)
        {
            const double t = duration * static_cast<double>(k) / static_cast<double>(num_samples - 1);
            const double fraction = 0.5 * (1.0 - std::cos(PI * t / duration));
            const double target_arc = fraction * total_length;

            // Locate the path segment containing target_arc.
            std::size_t seg = 0;
            while (seg + 2 < waypoints.size() && arc[seg + 1] < target_arc)
            {
                ++seg;
            }
            const double seg_length = arc[seg + 1] - arc[seg];
            const double alpha = seg_length > 1e-12
                ? (target_arc - arc[seg]) / seg_length
                : 0.0;

            trajectory_msgs::msg::JointTrajectoryPoint point;
            point.positions.resize(7);
            point.velocities.resize(7, 0.0);
            point.accelerations.resize(7, 0.0);
            for (std::size_t j = 0; j < 7; ++j)
            {
                point.positions[j] = waypoints[seg][j]
                    + alpha * (waypoints[seg + 1][j] - waypoints[seg][j]);
            }
            point.time_from_start = rclcpp::Duration::from_seconds(t);
            trajectory_msg.points[k] = point;
        }

        RCLCPP_INFO(this->get_logger(),
                    "OMPL found a collision-free path with %zu points. Path length %.4f rad, "
                    "time-parameterised to %.2f s (peak joint velocity %.2f rad/s, "
                    "peak joint acceleration %.2f rad/s^2).",
                    trajectory_msg.points.size(), total_length, duration,
                    total_length * PI / (2.0 * duration),
                    total_length * PI * PI / (2.0 * duration * duration));
        return true;
    }

private:
    void handlePlanMotion(
        const std::shared_ptr<panda_interfaces::srv::PlanMotion::Request> request,
        std::shared_ptr<panda_interfaces::srv::PlanMotion::Response> response)
    {
        if (planning_in_progress_.load(std::memory_order_acquire))
        {
            response->success = false;
            response->message = "Motion planning is already in progress.";
            response->trajectory = trajectory_msgs::msg::JointTrajectory();
            RCLCPP_WARN(this->get_logger(), "Ignoring /plan_motion request while a plan is already in progress.");
            return;
        }

        planning_in_progress_.store(true, std::memory_order_release);

        // Clear the flag on EVERY exit path, including the early returns below.
        // Those returns used to skip the reset at the end of the function, so a
        // single failed plan (no IK, collision, planning timeout) left the flag
        // stuck at true and every later request was rejected with "Motion
        // planning is already in progress." forever - the planner deadlocked
        // for the rest of the run.
        struct PlanningGuard
        {
            std::atomic_bool& flag;
            ~PlanningGuard() { flag.store(false, std::memory_order_release); }
        } planning_guard{planning_in_progress_};

        try
        {
            const auto& grasp_pose = request->grasp_pose;
            RCLCPP_INFO(this->get_logger(), "Received /plan_motion request: position(%f, %f, %f), orientation(%f, %f, %f, %f)",
                        grasp_pose.pose.position.x, grasp_pose.pose.position.y, grasp_pose.pose.position.z,
                        grasp_pose.pose.orientation.x, grasp_pose.pose.orientation.y, grasp_pose.pose.orientation.z, grasp_pose.pose.orientation.w);

            Eigen::Vector3d pos_world(grasp_pose.pose.position.x, grasp_pose.pose.position.y, grasp_pose.pose.position.z);
            Eigen::Quaterniond ori_world(grasp_pose.pose.orientation.w, grasp_pose.pose.orientation.x, grasp_pose.pose.orientation.y, grasp_pose.pose.orientation.z);

            Eigen::Isometry3d T_base_grasp = transformToPandaBase(
                pos_world,
                ori_world,
                T_world_base_.translation(),
                Eigen::Quaterniond(T_world_base_.linear()),
                HAND_OFFSET
            );

            std::vector<std::array<double, 7>> q_solution;
            const IkResult ik_result =
                solvePandaIK(T_base_grasp, current_joint_states_, q_solution);
            if (ik_result != IkResult::Success)
            {
                response->success = false;
                // The two failures need different handling upstream. A pose
                // that is out of reach can be retried from a different height;
                // a branch jump cannot, because the pose is reachable only by
                // swinging a joint through a huge arc. Prefix the message so
                // the caller can tell them apart without a new service field.
                response->message =
                    (ik_result == IkResult::BranchJump)
                        ? "IK_BRANCH_JUMP: the requested pose is reachable only "
                          "by swinging a single joint through a huge arc."
                        : "IK_UNREACHABLE: no in-limit IK solution exists for "
                          "the requested pose.";
                response->trajectory = trajectory_msgs::msg::JointTrajectory();
                return;
            }

            const auto& candidate = q_solution[0];
            // RCLCPP_INFO(this->get_logger(), "IK solution found: [%f, %f, %f, %f, %f, %f, %f]",
            //             candidate[0], candidate[1], candidate[2], candidate[3], candidate[4], candidate[5], candidate[6]);

            if (!checkCollision(candidate))
            {
                response->success = false;
                response->message = "Discarding IK solution because it is in collision or the service check failed.";
                response->trajectory = trajectory_msgs::msg::JointTrajectory();
                return;
            }

            trajectory_msgs::msg::JointTrajectory trajectory_msg;
            if (!planJointTrajectory(candidate, trajectory_msg))
            {
                response->success = false;
                response->message = "Planning failed for the IK goal within the configured time budget.";
                response->trajectory = trajectory_msgs::msg::JointTrajectory();
                return;
            }

            trajectory_publisher_->publish(trajectory_msg);
            response->success = true;
            response->message = "Motion plan generated successfully.";
            response->trajectory = trajectory_msg;
            RCLCPP_INFO(this->get_logger(), "Published joint trajectory on 'joint_trajectory' and returned it via /plan_motion.");
        }
        catch (const std::exception& ex)
        {
            response->success = false;
            response->message = std::string("Planning service failed: ") + ex.what();
            response->trajectory = trajectory_msgs::msg::JointTrajectory();
            RCLCPP_ERROR(this->get_logger(), "%s", response->message.c_str());
        }
    }

    void jointCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        current_joint_states_.fill(0.0);
        current_joint_names_.clear();

        if (!msg->name.empty())
        {
            current_joint_names_.reserve(msg->name.size());
            for (size_t i = 0; i < msg->name.size() && i < 7; ++i)
            {
                current_joint_names_.push_back(msg->name[i]);
                current_joint_states_[i] = msg->position[i];
            }
        }

        if (current_joint_names_.size() < 7)
        {
            current_joint_names_.clear();
            for (const char* joint_name : PANDA_JOINT_NAMES)
            {
                current_joint_names_.emplace_back(joint_name);
            }
        }
        else if (current_joint_names_.size() > 7)
        {
            current_joint_names_.resize(7);
        }
    }
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_subscriber_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr trajectory_publisher_;
    rclcpp::Service<panda_interfaces::srv::PlanMotion>::SharedPtr plan_motion_server_;
    rclcpp::CallbackGroup::SharedPtr collision_callback_group_;
    rclcpp::Client<panda_interfaces::srv::CollisionCheck>::SharedPtr collision_checker_client_;
    bool collision_service_available_{false};
    std::atomic_bool planning_in_progress_{false};

    Eigen::Isometry3d T_world_base_;
    std::array<double, 7> current_joint_states_{};
    std::vector<std::string> current_joint_names_;

};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MotionPlanner>();

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
