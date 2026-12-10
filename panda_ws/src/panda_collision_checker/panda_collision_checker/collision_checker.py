import numpy as np


class CollisionChecker:

    # NOTE: every set below holds MuJoCo *geom* names, not body names.
    # `check_configuration()` resolves contacts with `geom_id2name()`, so a
    # body name (e.g. "red_cube_main") would never match and the check would
    # silently pass for every configuration.

    # Arm link collision geoms. These must never touch the environment or the
    # object, regardless of whether the red-cube check is enabled.
    ARM_GEOMS = {
        "robot0_link0_collision",
        "robot0_link1_collision",
        "robot0_link2_collision",
        "robot0_link3_collision",
        "robot0_link4_collision",
        "robot0_link5_collision",
        "robot0_link6_collision",
        "robot0_link7_collision",
    }

    # Gripper collision geoms. The gripper has to reach the cube in order to
    # grasp it, so its cube check is gated by `red_cube_collision_enabled`.
    HAND_GEOMS = {
        "gripper0_hand_collision",
        "gripper0_finger1_collision",
        "gripper0_finger1_pad_collision",
        "gripper0_finger2_collision",
        "gripper0_finger2_pad_collision",
    }

    # Geometries belonging to the Panda that should participate
    # in environment collision checking.
    PANDA_GEOMS = ARM_GEOMS | HAND_GEOMS

    CUBE_GEOMS = {
        "red_cube_g0",
    }

    TABLE_GEOMS = {
        "table_collision",
    }

    CABINET_GEOMS = {
        "cabinet_back",
        "cabinet_left",
        "cabinet_right",
        "cabinet_bottom",
        "cabinet_top",
        "cabinet_shelf_1",
    }

    def __init__(self, env):
        self.env = env

    def _geom_name(self, geom_id):
        """Return the MuJoCo geom name for a geom id.

        All name sets in this class are geom names, so contacts must be
        resolved with `geom_id2name()` (not `body_id2name()`).
        """
        return self.env.sim.model.geom_id2name(geom_id)

    def _is_arm_cube_contact(self, geom1_name, geom2_name):
        return (
            (geom1_name in self.ARM_GEOMS and geom2_name in self.CUBE_GEOMS)
            or
            (geom2_name in self.ARM_GEOMS and geom1_name in self.CUBE_GEOMS)
        )

    def _is_hand_cube_contact(self, geom1_name, geom2_name):
        return (
            (geom1_name in self.HAND_GEOMS and geom2_name in self.CUBE_GEOMS)
            or
            (geom2_name in self.HAND_GEOMS and geom1_name in self.CUBE_GEOMS)
        )

    def check_configuration(self, joint_positions, red_cube_collision_enabled=True):

        joint_positions = np.asarray(
            joint_positions,
            dtype=float
        )

        if joint_positions.shape != (7,):
            raise ValueError(
                f"Expected 7 joint positions, "
                f"got {joint_positions.shape}"
            )

        # Set Panda joint configuration
        self.env.sim.data.qpos[
            self.env.robots[0]._ref_joint_pos_indexes
        ] = joint_positions

        # Recompute kinematics and contacts
        self.env.sim.forward()

        # Check all contacts
        for i in range(self.env.sim.data.ncon):

            contact = self.env.sim.data.contact[i]

            geom1_name = self._geom_name(contact.geom1)
            geom2_name = self._geom_name(contact.geom2)

            # Arm links must never touch the object. This is unconditional:
            # disabling the red-cube check only allows the *gripper* to close
            # around the cube, it must not let the forearm sweep through it.
            if self._is_arm_cube_contact(geom1_name, geom2_name):
                return True

            # Gripper <-> cube, gated so the fingers can reach the object.
            if red_cube_collision_enabled and self._is_hand_cube_contact(geom1_name, geom2_name):
                return True

            # Panda <-> table
            if (
                (
                    geom1_name in self.PANDA_GEOMS
                    and geom2_name in self.TABLE_GEOMS
                )
                or
                (
                    geom2_name in self.PANDA_GEOMS
                    and geom1_name in self.TABLE_GEOMS
                )
            ):
                # print(
                #     f"Collision: "
                #     f"{geom1_name} <-> {geom2_name}"
                # )
                return True

            # Panda <-> cabinet
            if (
                (
                    geom1_name in self.PANDA_GEOMS
                    and geom2_name in self.CABINET_GEOMS
                )
                or
                (
                    geom2_name in self.PANDA_GEOMS
                    and geom1_name in self.CABINET_GEOMS
                )
            ):
                # print(
                #     f"Collision: "
                #     f"{geom1_name} <-> {geom2_name}"
                # )
                return True
        # print("No collision detected.")
        return False