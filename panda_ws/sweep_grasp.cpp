// Reachability + IK-branch check for the GRASP pose.
//
// Mirrors motion_planner.cpp exactly:
//   world -> panda base -> HAND_OFFSET compensation -> franka_IK_EE
// and reproduces solvePandaIK()'s selection rule (closest to q_actual that
// satisfies the 0.1 rad joint-limit margin, else closest in-limit solution).
//
// Build:
//   g++ -O2 -I src/panda_planner/include/panda_planner sweep_grasp.cpp -o /tmp/sweep_grasp

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "Eigen/Dense"
#include "Eigen/Geometry"

#include "franka_ik_He.hpp"

// ---------------------------------------------------------------- constants
constexpr double HAND_OFFSET = -0.107;
constexpr double JOINT_LIMIT_WARNING_DISTANCE = 0.1;

// Panda base, world frame (measured from the MuJoCo scene).
const Eigen::Vector3d BASE_POS(0.0, -0.65, 0.912);
const Eigen::Quaterniond BASE_QUAT(0.70710678, 0.0, 0.0, 0.70710678); // w,x,y,z

// Grasp orientation, world frame (from task_planner.generate_grasp_pose).
const Eigen::Quaterniond GRASP_QUAT(-0.49981871, 0.49981871, 0.50018122, 0.50018122);

// The planner's OWN joint limits (TIGHTER than the datasheet).
const double QMIN[7] = {-2.7473, -1.6728, -2.7473, -2.9218, -2.7473, -0.0775, -2.7473};
const double QMAX[7] = { 2.7473,  1.6728,  2.7473, -0.2198,  2.7473,  3.6025,  2.7473};

// ---------------------------------------------------------------- helpers
Eigen::Isometry3d toBase(const Eigen::Vector3d& pos_world,
                         const Eigen::Quaterniond& quat_world)
{
    Eigen::Isometry3d T_world_base = Eigen::Isometry3d::Identity();
    T_world_base.translation() = BASE_POS;
    T_world_base.linear() = BASE_QUAT.toRotationMatrix();

    Eigen::Isometry3d T_world_grasp = Eigen::Isometry3d::Identity();
    T_world_grasp.translation() = pos_world;
    T_world_grasp.linear() = quat_world.toRotationMatrix();

    Eigen::Isometry3d T_base_grasp = T_world_base.inverse() * T_world_grasp;

    Eigen::Vector3d gripper_z_base = T_base_grasp.linear().col(2);
    T_base_grasp.translation() -= HAND_OFFSET * gripper_z_base;
    return T_base_grasp;
}

std::array<double, 16> toIKMatrix(const Eigen::Isometry3d& T)
{
    std::array<double, 16> r;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row)
            r[col * 4 + row] = T.matrix()(row, col);
    return r;
}

struct Result {
    bool found = false;
    bool used_margin = false;
    std::array<double, 7> q{};
    double distance = 0.0;
    double min_limit_distance = 0.0;
    int num_solutions = 0;
};

// Exact reproduction of solvePandaIK().
Result solvePandaIK(const Eigen::Vector3d& pos_world,
                    const std::array<double, 7>& q_actual)
{
    Result out;
    const auto O_T_EE = toIKMatrix(toBase(pos_world, GRASP_QUAT));

    bool found_in_limit = false, found_margin = false;
    double closest_in_limit_distance = std::numeric_limits<double>::infinity();
    double smallest_distance = std::numeric_limits<double>::infinity();
    double selected_min_limit = std::numeric_limits<double>::infinity();
    double closest_in_limit_min_limit = std::numeric_limits<double>::infinity();
    std::array<double, 7> closest_solution{}, closest_in_limit_solution{};

    for (double q7 = -3.0; q7 <= 3.0; q7 += 0.25) {
        auto solutions = franka_IK_EE(O_T_EE, q7, q_actual);
        for (const auto& solution : solutions) {
            bool valid = true, satisfies_margin = true;
            double min_limit_distance = std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < solution.size(); ++j) {
                const double q = solution[j];
                if (std::isnan(q) || std::isinf(q) || q < QMIN[j] || q > QMAX[j]) {
                    valid = false;
                    break;
                }
                min_limit_distance = std::min(
                    min_limit_distance,
                    std::min(q - QMIN[j], QMAX[j] - q));
                if (q < QMIN[j] + JOINT_LIMIT_WARNING_DISTANCE ||
                    q > QMAX[j] - JOINT_LIMIT_WARNING_DISTANCE) {
                    satisfies_margin = false;
                }
            }
            if (!valid) continue;
            ++out.num_solutions;

            double sq = 0.0;
            for (std::size_t j = 0; j < solution.size(); ++j) {
                const double d = solution[j] - q_actual[j];
                sq += d * d;
            }
            const double distance = std::sqrt(sq);

            if (distance < closest_in_limit_distance) {
                closest_in_limit_distance = distance;
                closest_in_limit_min_limit = min_limit_distance;
                closest_in_limit_solution = solution;
                found_in_limit = true;
            }
            if (satisfies_margin && distance < smallest_distance) {
                smallest_distance = distance;
                selected_min_limit = min_limit_distance;
                closest_solution = solution;
                found_margin = true;
            }
        }
    }

    if (!found_in_limit) return out;

    out.found = true;
    if (!found_margin) {
        out.q = closest_in_limit_solution;
        out.distance = closest_in_limit_distance;
        out.min_limit_distance = closest_in_limit_min_limit;
        out.used_margin = false;
    } else {
        out.q = closest_solution;
        out.distance = smallest_distance;
        out.min_limit_distance = selected_min_limit;
        out.used_margin = true;
    }
    return out;
}

void printQ(const char* label, const std::array<double, 7>& q)
{
    printf("%-14s [", label);
    for (int i = 0; i < 7; ++i) printf("%s%+.4f", i ? ", " : "", q[i]);
    printf("]\n");
}

int main()
{
    printf("GRASP IK-branch check (HAND_OFFSET = %.3f, margin = %.2f rad)\n\n",
           HAND_OFFSET, JOINT_LIMIT_WARNING_DISTANCE);

    // The configuration the arm actually reached at the end of SETUP in the
    // failing run (LOWER after UPPER), read from phase0_exit.csv.
    const std::array<double, 7> q_setup = {
        1.065634, 1.507157, -1.141514, -1.798700, -2.667288, 2.317037, 1.750000};

    // The cube pose the planner used for the GRASP request in that run.
    const Eigen::Vector3d grasp_target(0.000033, 0.107092, 1.016941);

    printQ("q at SETUP", q_setup);
    printf("GRASP target   (%.6f, %.6f, %.6f)\n\n",
           grasp_target.x(), grasp_target.y(), grasp_target.z());

    auto r = solvePandaIK(grasp_target, q_setup);
    if (!r.found) {
        printf("NO IK SOLUTION within the planner's joint limits.\n");
        return 1;
    }

    printf("valid solutions found : %d\n", r.num_solutions);
    printf("margin satisfied      : %s\n", r.used_margin ? "yes" : "NO (fallback)");
    printQ("selected", r.q);
    printf("joint-space distance  : %.6f rad\n", r.distance);
    printf("min joint-limit dist  : %.6f rad\n\n", r.min_limit_distance);

    printf("per-joint delta from SETUP:\n");
    for (int i = 0; i < 7; ++i) {
        printf("  q%d  %+8.4f -> %+8.4f   delta %+8.4f\n",
               i + 1, q_setup[i], r.q[i], r.q[i] - q_setup[i]);
    }

    // How far does the end effector travel if we interpolate in joint space?
    // A large joint-space distance for a small Cartesian displacement means the
    // solution is on a different IK branch.
    printf("\nCartesian displacement requested: %.4f m\n",
           (grasp_target - Eigen::Vector3d(0.000034, -0.012908, 1.017059)).norm());
    printf("Joint-space distance:             %.4f rad\n", r.distance);
    printf("Ratio (rad per metre):            %.2f\n", r.distance / 0.12);
    return 0;
}
