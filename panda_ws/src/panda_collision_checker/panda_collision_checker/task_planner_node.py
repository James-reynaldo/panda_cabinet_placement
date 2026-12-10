import rclpy
import numpy as np

from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_msgs.msg import Bool
from panda_interfaces.srv import PlanMotion
from panda_interfaces.srv import SetRedCubeCollisionEnabled
from .task_planner import TaskPlanner

class TaskPlannerNode(Node):
    # State machine states
    STATE_IDLE = 0
    STATE_WAITING_FOR_SETUP = 1
    STATE_WAITING_FOR_GRASP = 2
    STATE_WAITING_FOR_GRIPPER_CLOSE = 3
    STATE_WAITING_FOR_PRE_PLACE = 4
    STATE_WAITING_FOR_PLACE = 5
    STATE_WAITING_FOR_IDLE = 6
    STATE_DONE = 7
    STATE_WAITING_FOR_GRIPPER_OPEN = 8
    STATE_WAITING_FOR_RETREAT = 9

    def __init__(self):
        super().__init__('task_planner_node')
        # Setup planner: stand-off pose the arm moves to before approaching.
        #
        # This offset is measured along the gripper's approach axis, which maps
        # to world +Y, so a more negative value stands further back from the
        # cube. Measured clearance from the gripper geoms to the cube at the
        # resulting SETUP pose (negative = penetrating):
        #   offset   hand     finger   finger pad
        #   -0.13   +0.0409   +0.0008   +0.0055   <- fingers already touching
        #   -0.15   +0.0609   +0.0208   +0.0255
        #   -0.20   +0.1109   +0.0708   +0.0755
        # At -0.13 the fingers are 0.8 mm from the cube, so the arm nudges it
        # while travelling to the setup pose and the cube is already displaced
        # before the grasp even starts. -0.20 gives ~7 cm of finger clearance.
        self.setup_planner = TaskPlanner(grasp_offset=-0.20)
        # Grasp planner: offset=0 for actual grasp position
        self.grasp_planner = TaskPlanner(grasp_offset=-0.08)
        # Pre-place planner: approach the drawer with a 13 cm offset.
        self.pre_place_planner = TaskPlanner(grasp_offset=-0.13)

        self.idle_position = np.array([-0.1, -0.15, 0.86]) 
        
        self.latest_cube_pose = None
        self.current_state = self.STATE_IDLE
        self.setup_pose = None
        self.grasp_pose = None
        # Target inside the lower drawer, expressed in the cube_pose/world frame.
        self.target_drawer_position = None
        # The cube is 40x40x100 mm with its origin at its centre, and it is
        # carried with the 100 mm axis vertical.
        #
        # Compartment geometry, measured from the live model (world AABBs):
        #   cabinet_bottom   z 0.8000..0.8300  <- lower compartment FLOOR = 0.8300
        #   cabinet_shelf_1  z 0.9430..0.9670  <- lower compartment CEILING = 0.9430
        # so the compartment is 113 mm tall and the 100 mm cube has 13 mm slack.
        #
        # For the cube's base to rest on the floor its centre must be at
        # z = 0.8300 + 0.0500 = 0.8800, i.e. an end-effector target of ~0.8816.
        # That is NOT reachable: an IK sweep at this y shows no solution for
        # z 0.880..0.890 (the arm cannot get that low this far into the
        # cabinet). The lowest reachable z here is ~0.895, and even that is
        # within 0.1 rad of a joint limit.
        #
        # 0.903 is used instead. The cube is released 12.7 mm above the floor,
        # drops, and settles with its base exactly on the floor (measured:
        # bottom 0.8300) without sliding - the drop is harmless.
        self.lower_drawer_position = np.array([0.0, 0.1, 0.903])
        self.upper_drawer_position = np.array([0.0, 0.1, 1.07])  # Adjusted to be above the drawer for placement
        # How far to pull straight back out of the compartment after releasing
        # the cube, measured along -Y from the placement pose. 0.15 m puts the
        # end effector at y = -0.05, well clear of the front opening (y = 0.15)
        # and of the cube, and is reachable with a 0.19 rad joint-limit margin.
        self.retreat_distance = 0.15
        self.pre_place_pose = None
        self.place_pose = None
        self.retreat_pose = None
        self.gripper_close_timer = None
        self.gripper_open_timer = None
        self.pending_setup_restart = False
        # How much to raise the grasp target when the planner reports the pose
        # as unreachable. See _retry_grasp_higher for the measurements behind
        # these values. Tried in order, one per failed attempt.
        self.GRASP_RETRY_HEIGHTS = (0.0245, 0.0415, 0.0585)
        self._grasp_retry_index = 0
        self._grasp_base_position = None
        # Set once the cube has been released into a drawer. The cube then rests
        # at y ~= 0.184, past the drawer front (y = 0.15), and its centre sits
        # at z = 0.8799. A grasp target derived from that centre is at the edge
        # of the arm's reach: an IK sweep shows the near branch disappears
        # between y = 0.080 and y = 0.104 because q2 would have to exceed its
        # 1.6728 rad limit. Only the elbow-down branch survives, and it needs a
        # 5.41 rad (~310 degree) swing on q5 - the "arm rotates almost a full
        # turn instead of moving forward" the operator sees.
        #
        # Raising the grasp target brings the near branch back (see
        # _retry_grasp_higher), so retrieval works. This flag only records that
        # the cube is in a drawer, for logging.
        self.cube_placed = False


        self.pose_subscription = self.create_subscription(
            PoseStamped,
            'cube_pose',
            self.cube_pose_callback,
            10
        )

        self.drawer_target_subscription = self.create_subscription(
            String,
            '/drawer_target',
            self.drawer_target_callback,
            10
        )
        self.plan_motion_client = self.create_client(PlanMotion, '/plan_motion')
        self.red_cube_collision_client = self.create_client(
            SetRedCubeCollisionEnabled,
            '/set_red_cube_collision_enabled'
        )

        if not self.red_cube_collision_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn("/set_red_cube_collision_enabled service not available yet; red-cube gating will be skipped until it appears.")
        
        # Subscribe to motion completion signal
        self.motion_completed_subscription = self.create_subscription(
            Bool,
            '/motion_completed',
            self.motion_completed_callback,
            10
        )

        self.gripper_command_publisher = self.create_publisher(Bool, '/gripper_command', 10)
        # Initial state transition: start with requesting setup pose
        self.setup_timer = self.create_timer(2.0, self._request_setup_motion)
        self.get_logger().info("Task Planner Node initialized. Waiting for cube pose to request setup motion.")

    def drawer_target_callback(self, msg):
        """Handle drawer target messages to determine which drawer to place the cube in."""
        if msg.data == "lower":
            self.target_drawer_position = self.lower_drawer_position
            self.get_logger().info("Drawer target set to LOWER drawer.")
        elif msg.data == "upper":
            self.target_drawer_position = self.upper_drawer_position
            self.get_logger().info("Drawer target set to UPPER drawer.")
        else:
            self.get_logger().warn(f"Received unknown drawer target: {msg.data}. Ignoring.")
            return

        if self.current_state == self.STATE_IDLE or self.current_state == self.STATE_DONE:
            self.get_logger().info("New drawer target received; starting setup motion.")
            self.current_state = self.STATE_IDLE
            self.pending_setup_restart = False
            self._request_setup_motion()
        else:
            self.pending_setup_restart = True
            self.get_logger().info(
                f"New drawer target received while a motion sequence is active; will restart setup after completion."
            )

    def cube_pose_callback(self, msg):
        # Store the latest cube pose for use when generating motion plans
        self.latest_cube_pose = msg
        self.get_logger().debug(
            f"Updated latest cube pose: frame_id={msg.header.frame_id}, "
            f"position=({msg.pose.position.x}, {msg.pose.position.y}, {msg.pose.position.z})"
        )

    def _set_red_cube_collision_enabled(self, enabled, on_done=None):
        """Ask the collision checker to enable or disable red-cube collisions.

        This must not block. The node runs on a single-threaded executor, so a
        blocking spin_until_future_complete() inside a callback can never
        receive the service response - the executor is busy running this very
        callback. Every call used to burn the full 5 s timeout, which showed up
        as a dead pause between motions. The worst one was between SETUP and
        GRASP, where the arm sat motionless for 5 s and it looked like the
        grasp had been skipped.

        The request is sent asynchronously and `on_done` is invoked once the
        response arrives, so the caller can chain the next motion without
        stalling the executor.
        """
        if not self.red_cube_collision_client.service_is_ready():
            self.get_logger().warn(
                "/set_red_cube_collision_enabled service is not ready; skipping red-cube collision update."
            )
            if on_done is not None:
                on_done()
            return

        request = SetRedCubeCollisionEnabled.Request()
        request.enabled = bool(enabled)
        future = self.red_cube_collision_client.call_async(request)

        finished = {"done": False}
        watchdog = {"timer": None}

        def _finish(timeout_message=None):
            if finished["done"]:
                return
            finished["done"] = True
            if watchdog["timer"] is not None:
                watchdog["timer"].cancel()
                watchdog["timer"] = None
            if timeout_message is not None:
                self.get_logger().warn(timeout_message)
            if on_done is not None:
                on_done()

        def _handle_response(fut):
            try:
                response = fut.result()
            except Exception as exc:
                self.get_logger().error(
                    f"/set_red_cube_collision_enabled service call failed: {exc}"
                )
            else:
                self.get_logger().info(response.message)
            _finish()

        future.add_done_callback(_handle_response)

        # Safety net: if the service never answers, do not stall the sequence.
        watchdog["timer"] = self.create_timer(
            5.0,
            lambda: _finish("/set_red_cube_collision_enabled service call timed out."),
        )

    def _request_setup_motion(self):
        """Request motion to setup/pre-grasp pose."""
        if self.latest_cube_pose is None:
            self.get_logger().warn("No cube pose available yet; waiting for cube_pose message.")
            return

        if self.target_drawer_position is None:
            self.get_logger().warn("No drawer target defined yet; waiting before requesting setup motion.")
            return

        if self.cube_placed:
            # The cube is in a drawer. That is fine - the grasp target is
            # raised automatically when the low pose is unreachable (see
            # _retry_grasp_higher), so a retrieval sequence works. Just note it
            # so the log makes the situation clear.
            self.get_logger().info(
                "Cube is already in a drawer; starting a retrieval sequence."
            )

        if self.current_state != self.STATE_IDLE:
            # Timer is no longer needed; cancel it
            return

        # The startup timer has done its job once a sequence actually starts.
        if self.setup_timer is not None:
            self.setup_timer.cancel()
            self.setup_timer = None

        self._set_red_cube_collision_enabled(True)
        self.current_state = self.STATE_WAITING_FOR_SETUP
        
        cube_msg = self.latest_cube_pose
        cube_pos = np.array([
            cube_msg.pose.position.x,
            cube_msg.pose.position.y,
            cube_msg.pose.position.z,
        ])
        cube_ori = np.array([
            cube_msg.pose.orientation.x,
            cube_msg.pose.orientation.y,
            cube_msg.pose.orientation.z,
            cube_msg.pose.orientation.w,
        ])

        # Generate setup pose using approach offset (0.13)
        setup_position, setup_orientation = self.setup_planner.generate_grasp_pose(cube_pos, cube_ori)
        self.setup_pose = (setup_position, setup_orientation)

        self._send_plan_request(self.setup_pose, "SETUP")

    def _request_grasp_motion(self):
        """Request motion to grasp pose."""
        if self.latest_cube_pose is None:
            self.get_logger().warn("No cube pose available; cannot request grasp motion.")
            self.current_state = self.STATE_IDLE
            return

        self.current_state = self.STATE_WAITING_FOR_GRASP

        cube_msg = self.latest_cube_pose
        cube_pos = np.array([
            cube_msg.pose.position.x,
            cube_msg.pose.position.y,
            cube_msg.pose.position.z,
        ])
        cube_ori = np.array([
            cube_msg.pose.orientation.x,
            cube_msg.pose.orientation.y,
            cube_msg.pose.orientation.z,
            cube_msg.pose.orientation.w,
        ])

        # Generate grasp pose using zero offset (actual grasp position)
        grasp_position, grasp_orientation = self.grasp_planner.generate_grasp_pose(cube_pos, cube_ori)
        self.grasp_pose = (grasp_position, grasp_orientation)
        # Remember the unmodified target: the retry heights are absolute offsets
        # from it, not increments on the previous attempt.
        self._grasp_base_position = np.array(grasp_position, dtype=float)
        self._grasp_retry_index = 0

        self._send_plan_request(self.grasp_pose, "GRASP")

    def _retry_grasp_higher(self):
        """Retry the grasp from a higher target after an unreachable pose.

        The grasp target is derived from the cube's CENTRE height. Once the cube
        has been placed in the lower drawer it settles with its centre at
        z = 0.8799, so the target lands at z = 0.8785 - and an IK sweep at that
        depth shows the near branch disappears there. Only the elbow-down branch
        survives, and it needs a 5.41 rad (~310 degree) swing on q5, which is
        the "arm rotates almost a full turn" the operator sees.

        Raising the target brings the near branch back:

            grasp z    in-limit solutions   nearest     q5
            0.8785            1             5.752 rad   +2.711   <- wild branch
            0.8900            0             -           -        <- unreachable
            0.9030            2             0.952 rad   -2.533   <- near branch
            0.9200            4             0.836 rad   -2.606

        The cube is 100 mm tall (top at 0.9299) and the compartment ceiling is
        at 0.9430, so grasping at 0.903 is still 23 mm above the cube's centre -
        a valid grip on the cube body, and it fits under the ceiling.

        Returns True if another attempt was dispatched.
        """
        if self.grasp_pose is None or self._grasp_base_position is None:
            return False

        self._grasp_retry_index += 1
        if self._grasp_retry_index > len(self.GRASP_RETRY_HEIGHTS):
            self.get_logger().error(
                "Grasp pose is unreachable at every retry height "
                f"({self.GRASP_RETRY_HEIGHTS}); giving up."
            )
            self.current_state = self.STATE_IDLE
            return False

        # Absolute offset from the original target, NOT an increment on the
        # previous attempt - otherwise the heights compound and the last one
        # ends up above the compartment ceiling.
        lift = self.GRASP_RETRY_HEIGHTS[self._grasp_retry_index - 1]
        position = self._grasp_base_position.copy()
        position[2] += lift
        self.grasp_pose = (position, self.grasp_pose[1])

        self.get_logger().warn(
            f"Grasp pose unreachable; retrying {lift * 1000:.0f} mm higher "
            f"(z={position[2]:.4f})."
        )
        self.current_state = self.STATE_WAITING_FOR_GRASP
        self._send_plan_request(self.grasp_pose, "GRASP")
        return True

    def _request_pre_place_motion(self):
        """Request motion to the approach pose above the lower drawer."""
        if self.grasp_pose is None:
            self.get_logger().error("No grasp pose is available; cannot request pre-place motion.")
            self.current_state = self.STATE_IDLE
            return

        self.current_state = self.STATE_WAITING_FOR_PRE_PLACE

        self.pre_place_pose = self.pre_place_planner.generate_approach_pose(
            self.target_drawer_position,
            self.grasp_pose[1],
        )
        self._send_plan_request(self.pre_place_pose, "PRE_PLACE_IN_LOWER_DRAWER")

    def _request_place_motion(self):
        """Request motion from the pre-place pose to the lower-drawer target."""
        if self.grasp_pose is None:
            self.get_logger().error("No grasp pose is available; cannot request placement motion.")
            self.current_state = self.STATE_IDLE
            return

        self.current_state = self.STATE_WAITING_FOR_PLACE

        # Keep the end-effector orientation used to grasp the cube while
        # descending from the pre-place pose to the lower-drawer target.
        self.place_pose = (self.target_drawer_position, self.grasp_pose[1])
        self._send_plan_request(self.place_pose, "PLACE_IN_LOWER_DRAWER")

    def _request_idle_motion(self):
        """Request motion to the idle pose while keeping the current orientation."""
        if self.grasp_pose is None:
            self.get_logger().error("No grasp pose is available; cannot request idle motion.")
            self.current_state = self.STATE_IDLE
            return

        self.current_state = self.STATE_WAITING_FOR_IDLE

        idle_pose = (self.idle_position, self.grasp_pose[1])
        self._send_plan_request(idle_pose, "IDLE")

    def _close_gripper_then_request_pre_place(self):
        """Give the gripper command one control cycle before transporting the cube."""
        if self.gripper_close_timer is not None:
            self.gripper_close_timer.cancel()
            self.gripper_close_timer = None

        self.get_logger().info("Gripper closed. Requesting lower-drawer pre-place motion.")
        self._request_pre_place_motion()

    def _open_gripper_then_request_retreat(self):
        """Give the gripper command time to open before retreating from the cube."""
        if self.gripper_open_timer is not None:
            self.gripper_open_timer.cancel()
            self.gripper_open_timer = None

        self.get_logger().info("Gripper opened. Requesting straight retreat out of the drawer.")
        self._request_retreat_motion()

    def _request_retreat_motion(self):
        """Pull straight back along -Y, out of the compartment, before going idle.

        Planning the idle pose directly from the placement pose produces a
        joint-space arc: measured, the end effector dips ~11 mm while it
        travels backwards. The open fingers sweep down through the cube on the
        way and drag it ~20 mm forward, until it overhangs the front lip.

        Retreating to a nearby pose first keeps the move short, and because the
        target keeps the placement z the end effector leaves the compartment
        horizontally instead of dipping. The long move to the idle pose then
        starts from outside the cabinet, where there is nothing to drag.
        """
        if self.grasp_pose is None or self.target_drawer_position is None:
            self.get_logger().error("No placement pose available; cannot request retreat motion.")
            self.current_state = self.STATE_IDLE
            return

        self.current_state = self.STATE_WAITING_FOR_RETREAT

        retreat_position = np.array([
            self.target_drawer_position[0],
            self.target_drawer_position[1] - self.retreat_distance,
            self.target_drawer_position[2],
        ])
        self.retreat_pose = (retreat_position, self.grasp_pose[1])
        self._send_plan_request(self.retreat_pose, "RETREAT")

    def _send_plan_request(self, pose_tuple, motion_type):
        """Send a motion plan request to the motion planner."""
        position, orientation = pose_tuple

        request = PlanMotion.Request()
        request.grasp_pose.header = self.latest_cube_pose.header
        request.grasp_pose.pose.position.x = position[0]
        request.grasp_pose.pose.position.y = position[1]
        request.grasp_pose.pose.position.z = position[2]
        request.grasp_pose.pose.orientation.x = orientation[0]
        request.grasp_pose.pose.orientation.y = orientation[1]
        request.grasp_pose.pose.orientation.z = orientation[2]
        request.grasp_pose.pose.orientation.w = orientation[3]

        if not self.plan_motion_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("/plan_motion service not available.")
            self.current_state = self.STATE_IDLE
            return

        future = self.plan_motion_client.call_async(request)
        future.add_done_callback(lambda f: self._plan_response_callback(f, motion_type))

        self.get_logger().info(
            f"Requested {motion_type} motion plan: frame_id={self.latest_cube_pose.header.frame_id}, "
            f"position={position}, orientation={orientation}"
        )

    def motion_completed_callback(self, msg):
        """Handle motion completion signal from MuJoCo."""
        if not msg.data:
            return  # Ignore False messages

        if self.current_state == self.STATE_WAITING_FOR_SETUP:
            self.get_logger().info("Setup motion completed. Disabling red-cube collisions for grasp motion.")
            self._set_red_cube_collision_enabled(False, on_done=self._request_grasp_motion)
        elif self.current_state == self.STATE_WAITING_FOR_GRASP:
            self.get_logger().info("Grasp motion completed. Closing gripper.")
            self.gripper_command_publisher.publish(Bool(data=True))  # Close the gripper
            self.current_state = self.STATE_WAITING_FOR_GRIPPER_CLOSE
            # The simulator applies gripper commands in its control loop. Wait
            # briefly before starting the trajectory that transports the cube.
            self.gripper_close_timer = self.create_timer(
                0.25, self._close_gripper_then_request_pre_place
            )
        elif self.current_state == self.STATE_WAITING_FOR_PRE_PLACE:
            self.get_logger().info("Pre-place motion completed. Requesting lower-drawer placement motion.")
            self._request_place_motion()
        elif self.current_state == self.STATE_WAITING_FOR_PLACE:
            self.get_logger().info("Lower-drawer placement motion completed. Opening gripper.")
            self.gripper_command_publisher.publish(Bool(data=False))  # Release the cube
            # The cube is now in the drawer. Record it so the log makes a later
            # retrieval sequence obvious; the grasp target is raised
            # automatically when the low pose is unreachable.
            self.cube_placed = True
            self.current_state = self.STATE_WAITING_FOR_GRIPPER_OPEN
            # The simulator applies gripper commands in its control loop. Wait
            # for the fingers to actually open before retreating, so the
            # retreat does not start while they are still gripping the cube.
            # Red-cube collisions stay disabled until the retreat is finished:
            # the arm is still inside the compartment, and enabling the check
            # here makes the planner detour around the cube it just released.
            self.gripper_open_timer = self.create_timer(
                0.25, self._open_gripper_then_request_retreat
            )
        elif self.current_state == self.STATE_WAITING_FOR_RETREAT:
            self.get_logger().info("Retreat motion completed. Re-enabling red-cube collisions and returning to idle.")
            self._set_red_cube_collision_enabled(True, on_done=self._request_idle_motion)
        elif self.current_state == self.STATE_WAITING_FOR_IDLE:
            self.get_logger().info("Idle motion completed.")
            self.current_state = self.STATE_DONE
            if self.pending_setup_restart and self.target_drawer_position is not None:
                self.get_logger().info("Pending drawer target restart detected; starting setup motion again.")
                self.pending_setup_restart = False
                self.current_state = self.STATE_IDLE
                # _request_setup_motion enables red-cube collisions itself.
                self._request_setup_motion()
        else:
            # Ignore completion signals if not waiting for motion
            self.get_logger().debug(f"Received /motion_completed but not waiting for motion (state={self.current_state})")


    def _plan_response_callback(self, future, motion_type="UNKNOWN"):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f"/plan_motion service call failed: {exc}")
            self.current_state = self.STATE_IDLE
            return

        self.get_logger().info(
            f"Plan response for {motion_type}: success={response.success}, message={response.message}, "
            f"trajectory_points={len(response.trajectory.points)}"
        )

        if response.success:
            self.get_logger().info(f"{motion_type} motion plan succeeded; waiting for execution to complete.")
        else:
            # A GRASP that fails because the pose is out of reach is worth
            # retrying from a higher target: the cube sits low in the drawer,
            # and the near IK branch only exists a little higher up. A branch
            # jump is retried the same way - the pose is reachable only by
            # swinging a joint through a huge arc, and raising the target is
            # exactly what moves it back onto the near branch.
            if motion_type == "GRASP" and (
                response.message.startswith("IK_UNREACHABLE")
                or response.message.startswith("IK_BRANCH_JUMP")
            ):
                if self._retry_grasp_higher():
                    return

            self.get_logger().warn(f"{motion_type} motion plan failed; resetting to idle state.")
            self.current_state = self.STATE_IDLE
            self.pending_setup_restart = False

def main(args=None):

    rclpy.init(args=args)

    node = TaskPlannerNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
