// Reachability sweep for the PLACE pose.
//
// Mirrors motion_planner.cpp exactly:
//   world -> panda base -> HAND_OFFSET compensation -> franka_IK_EE
// so the numbers here match what the planner actually does.
//
// Build:
//   g++ -O2 -I src/panda_planner/include/panda_planner sweep_place.cpp -o /tmp/sweep_place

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

// Measured while carrying the cube (phase0_exit.csv, PLACE completion).
constexpr double CUBE_MINUS_EEF_Y = -0.0061;
constexpr double CUBE_MINUS_EEF_Z = -0.0018;

// Cabinet geometry, world frame (measured from the MuJoCo scene).
constexpr double FLOOR_TOP_Z = 0.8500;   // cabinet_bottom top face
constexpr double SHELF_BOTTOM_Z = 0.9630; // cabinet_shelf_1 bottom face
constexpr double FRONT_OPENING_Y = 0.1500;
constexpr double CUBE_HALF_Z = 0.0500;

// Panda base, world frame (measured from the MuJoCo scene).
const Eigen::Vector3d BASE_POS(0.0, -0.65, 0.912);
const Eigen::Quaterniond BASE_QUAT(0.70710678, 0.0, 0.0, 0.70710678); // w,x,y,z

// Grasp orientation, world frame (from task_planner.generate_grasp_pose).
const Eigen::Quaterniond GRASP_QUAT(-0.49981871, 0.49981871, 0.50018122, 0.50018122);

// Joint limits (Panda).
const double QMIN[7] = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
const double QMAX[7] = { 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973};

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

bool withinLimits(const std::array<double, 7>& q, double margin)
{
    for (int i = 0; i < 7; ++i) {
        if (!std::isfinite(q[i])) return false;
        if (q[i] < QMIN[i] + margin || q[i] > QMAX[i] - margin) return false;
    }
    return true;
}

struct Hit {
    bool found = false;
    std::array<double, 7> q{};
    double q7 = 0.0;
    double margin = 0.0;
};

// Try every q7 seed and every IK branch; keep the solution with the largest
// joint-limit margin (the planner prefers solutions away from the limits).
Hit solve(const Eigen::Vector3d& pos_world, double margin)
{
    Hit best;
    const auto O_T_EE = toIKMatrix(toBase(pos_world, GRASP_QUAT));
    const std::array<double, 7> q_seed = {0, 0, 0, -1.5, 0, 1.5, 0};

    for (int k = 0; k <= 24; ++k) {
        const double q7 = -2.8 + k * (5.6 / 24.0);
        auto sols = franka_IK_EE(O_T_EE, q7, q_seed);
        for (auto& q : sols) {
            if (!withinLimits(q, margin)) continue;
            double m = std::numeric_limits<double>::max();
            for (int i = 0; i < 7; ++i)
                m = std::min(m, std::min(q[i] - QMIN[i], QMAX[i] - q[i]));
            if (!best.found || m > best.margin) {
                best.found = true;
                best.q = q;
                best.q7 = q7;
                best.margin = m;
            }
        }
    }
    return best;
}

int main()
{
    printf("PLACE reachability sweep (HAND_OFFSET = %.3f)\n", HAND_OFFSET);
    printf("Cube offset from eef while grasped: dy=%+.4f dz=%+.4f\n",
           CUBE_MINUS_EEF_Y, CUBE_MINUS_EEF_Z);
    printf("Target: cube bottom on floor (z=%.4f), top clear of shelf (z=%.4f)\n",
           FLOOR_TOP_Z, SHELF_BOTTOM_Z);
    printf("=> cube centre z must be in [%.4f, %.4f]  => eef z in [%.4f, %.4f]\n\n",
           FLOOR_TOP_Z + CUBE_HALF_Z, SHELF_BOTTOM_Z - CUBE_HALF_Z,
           FLOOR_TOP_Z + CUBE_HALF_Z - CUBE_MINUS_EEF_Z,
           SHELF_BOTTOM_Z - CUBE_HALF_Z - CUBE_MINUS_EEF_Z);

    printf("Requested eef_y -> reachable? (eef_z = 0.9018, x = 0)\n");
    printf("  y_req   IK_target_y   sols   margin   cube_y   cube_z   verdict\n");

    const double eef_z = 0.9018; // new PLACE target z

    for (double y = -0.10; y <= 0.20001; y += 0.02) {
        Eigen::Vector3d p(0.0, y, eef_z);
        Hit h = solve(p, 0.0);
        Hit h_safe = solve(p, 0.1);

        const double cube_y = y + CUBE_MINUS_EEF_Y;
        const double cube_z = eef_z + CUBE_MINUS_EEF_Z;

        const char* verdict;
        if (!h.found)                       verdict = "NO IK";
        else if (!h_safe.found)             verdict = "IK but no 0.1 margin";
        else if (cube_y < FRONT_OPENING_Y)  verdict = "reachable, cube OUTSIDE";
        else                                verdict = "reachable, cube INSIDE";

        printf("  %+6.3f   %+10.4f   %4s   %6.3f   %+7.4f  %+7.4f   %s\n",
               y, y + 0.107, h.found ? "yes" : "no", h.margin,
               cube_y, cube_z, verdict);
    }

    printf("\nBest reachable eef_y with a 0.1 rad joint-limit margin:\n");
    double best_y = 0.0;
    bool any = false;
    for (double y = -0.10; y <= 0.20001; y += 0.005) {
        Eigen::Vector3d p(0.0, y, eef_z);
        if (solve(p, 0.1).found) { best_y = y; any = true; }
    }
    if (any) {
        printf("  y_req = %+.4f  -> cube_y = %+.4f  (front opening %+.4f)\n",
               best_y, best_y + CUBE_MINUS_EEF_Y, FRONT_OPENING_Y);
        printf("  cube is %s the cabinet\n",
               (best_y + CUBE_MINUS_EEF_Y) > FRONT_OPENING_Y ? "INSIDE" : "OUTSIDE");
    } else {
        printf("  none\n");
    }
    return 0;
}
