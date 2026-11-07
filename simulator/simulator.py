import xml.etree.ElementTree as ET

import numpy as np
import robosuite as suite
from custom_objects import MeshObject
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.tasks import ManipulationTask

# 1. Put your mesh file in simulator/meshes/ and set its filename here
MESH_FILE = "icosahedron.obj"
MESH_SCALE = 0.03  # the icosahedron is ~2 units wide, so this makes it ~6 cm


class CustomObjectLiftEnv(Lift):
    """The Lift task, with the red cube swapped for our custom mesh object."""

    def _load_model(self):
        super()._load_model()
        self.cube = MeshObject("my_object", MESH_FILE, scale=MESH_SCALE)
        objects = [self.cube]

        self.placement_initializer.reset()
        self.placement_initializer.add_objects(objects)

        # by default Lift samples in a 6 cm square, incrases to 30cm
        self.placement_initializer.x_range = [-0.15, 0.15]
        self.placement_initializer.y_range = [-0.15, 0.15]

        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=objects,
        )

        # By default MuJoCo gives a mesh only 1 contact point with the table, so a resting face
        # wobbles forever. multiccd generates several contact points per face so it settles.
        ET.SubElement(self.model.root.find("option"), "flag", multiccd="enable")

    def reward(self, action=None):
        """TODO: implement extra reward for stability"""
        # lift_reward = super().reward(action)  # Lift's original reward
        return

    def _check_success(self):
        """TODO"""
        return False


# 2. Create the environment by its class name (robosuite registers it automatically)
env = suite.make(
    env_name="CustomObjectLiftEnv",
    robots="Panda",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
)

# reset the environment
env.reset()

for i in range(1000):
    action = np.random.randn(*env.action_spec[0].shape) * 0.1
    obs, reward, done, info = env.step(action)  # take action in the environment
    env.render()  # render on display
