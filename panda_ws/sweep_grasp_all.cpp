// Enumerate EVERY IK solution for a pose, to see whether a nearby branch exists.
//
// Build:
//   g++ -O2 -I src/panda_planner/include/panda_planner sweep_grasp_all.cpp -o /tmp/sweep_grasp_all

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include <algorithm>

#include "Eigen/Dense"
#include "Eigen/Geometry"

#include "franka_ik_He.hpp"

constexpr double HAND_OFFSET = -0.107;
constexpr double JOINT_LIMIT_WARNING_DISTANCE = 0.1;

const Eigen::Vector3d BASE_POS(0.0, -0.65, 0.912);
const Eigen::Quaterniond BASE_QUAT(0.70710678, 0.0, 0.0, 0.70710678);
// ROS xyzw (-0.50025074, 0.50024357, 0.49975631, 0.49974913) -> Eigen wxyz.
// NOTE: Eigen::Quaterniond takes (w, x, y, z). Getting this wrong silently
// produces a DIFFERENT rotation and makes every sweep report nonsense.
// Overridable from the command line: pass 4 extra args (x y z w, ROS order).
Eigen::Quaterniond GRASP_QUAT(0.49974913, -0.50025074, 0.50024357, 0.49975631);

const double QMIN[7] = {-2.7473, -1.6728, -2.7473, -2.9218, -2.7473, -0.0775, -2.7473};
const double QMAX[7] = { 2.7473,  1.6728,  2.7473, -0.2198,  2.7473,  3.6025,  2.7473};

Eigen::Isometry3d toBase(const Eigen::Vector3d& pos_world)
{
    Eigen::Isometry3d T_world_base = Eigen::Isometry3d::Identity();
    T_world_base.translation() = BASE_POS;
    T_world_base.linear() = BASE_QUAT.toRotationMatrix();

    Eigen::Isometry3d T_world_grasp = Eigen::Isometry3d::Identity();
    T_world_grasp.translation() = pos_world;
    T_world_grasp.linear() = GRASP_QUAT.toRotationMatrix();

    Eigen::Isometry3d T_base_grasp = T_world_base.inverse() * T_world_grasp;
    T_base_grasp.translation() -= HAND_OFFSET * T_base_grasp.linear().col(2);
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

struct Sol {
    std::array<double, 7> q{};
    double distance = 0.0;
    double min_limit = 0.0;
    bool margin = false;
};

int main(int argc, char** argv)
{
    // Default: the GRASP target from the failing LOWER-after-UPPER run.
    Eigen::Vector3d target(0.000033, 0.107092, 1.016941);
    if (argc >= 4)
        target = Eigen::Vector3d(atof(argv[1]), atof(argv[2]), atof(argv[3]));

    // The configuration the arm reached at the end of SETUP.
    std::array<double, 7> q_actual = {
        1.065634, 1.507157, -1.141514, -1.798700, -2.667288, 2.317037, 1.750000};
    if (argc >= 11)
        for (int i = 0; i < 7; ++i) q_actual[i] = atof(argv[4 + i]);

    // Optional orientation override, ROS xyzw order (args 11..14).
    if (argc >= 15) {
        const double qx = atof(argv[11]), qy = atof(argv[12]);
        const double qz = atof(argv[13]), qw = atof(argv[14]);
        GRASP_QUAT = Eigen::Quaterniond(qw, qx, qy, qz);
        GRASP_QUAT.normalize();
    }

    printf("Target (%.6f, %.6f, %.6f)\n", target.x(), target.y(), target.z());
    printf("Quat xyzw (%.8f, %.8f, %.8f, %.8f)\n",
           GRASP_QUAT.x(), GRASP_QUAT.y(), GRASP_QUAT.z(), GRASP_QUAT.w());
    printf("q_actual [");
    for (int i = 0; i < 7; ++i) printf("%s%+.4f", i ? ", " : "", q_actual[i]);
    printf("]\n\n");

    const auto O_T_EE = toIKMatrix(toBase(target));

    std::vector<Sol> all;
    for (double q7 = -3.0; q7 <= 3.0; q7 += 0.25) {
        auto solutions = franka_IK_EE(O_T_EE, q7, q_actual);
        for (const auto& s : solutions) {
            bool valid = true, margin = true;
            double min_limit = std::numeric_limits<double>::infinity();
            for (int j = 0; j < 7; ++j) {
                if (std::isnan(s[j]) || std::isinf(s[j]) || s[j] < QMIN[j] || s[j] > QMAX[j]) {
                    valid = false; break;
                }
                min_limit = std::min(min_limit, std::min(s[j] - QMIN[j], QMAX[j] - s[j]));
                if (s[j] < QMIN[j] + JOINT_LIMIT_WARNING_DISTANCE ||
                    s[j] > QMAX[j] - JOINT_LIMIT_WARNING_DISTANCE) margin = false;
            }
            if (!valid) continue;

            double sq = 0.0;
            for (int j = 0; j < 7; ++j) { const double d = s[j] - q_actual[j]; sq += d * d; }
            Sol sol;
            sol.q = s;
            sol.distance = std::sqrt(sq);
            sol.min_limit = min_limit;
            sol.margin = margin;
            all.push_back(sol);
        }
    }

    // Deduplicate (the q7 sweep returns the same branch many times).
    std::vector<Sol> uniq;
    for (const auto& s : all) {
        bool dup = false;
        for (const auto& u : uniq) {
            double m = 0.0;
            for (int j = 0; j < 7; ++j) m = std::max(m, std::fabs(s.q[j] - u.q[j]));
            if (m < 1e-6) { dup = true; break; }
        }
        if (!dup) uniq.push_back(s);
    }
    std::sort(uniq.begin(), uniq.end(),
              [](const Sol& a, const Sol& b) { return a.distance < b.distance; });

    printf("distinct in-limit solutions: %zu\n\n", uniq.size());
    printf("%-4s %-9s %-9s %-6s  %s\n", "#", "dist(rad)", "minLimit", "margin", "q1..q7");
    for (std::size_t i = 0; i < uniq.size(); ++i) {
        printf("%-4zu %-9.4f %-9.4f %-6s  [", i, uniq[i].distance, uniq[i].min_limit,
               uniq[i].margin ? "yes" : "NO");
        for (int j = 0; j < 7; ++j) printf("%s%+.3f", j ? ", " : "", uniq[i].q[j]);
        printf("]\n");
    }

    if (!uniq.empty()) {
        printf("\nclosest overall      : %.4f rad (margin %s)\n",
               uniq[0].distance, uniq[0].margin ? "ok" : "VIOLATED");
        for (const auto& s : uniq)
            if (s.margin) {
                printf("closest with margin  : %.4f rad\n", s.distance);
                break;
            }
    }
    return 0;
}
