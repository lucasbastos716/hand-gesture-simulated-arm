
import pybullet as p
import pybullet_data
import time

# Start the simulator
p.connect(p.GUI)

# Tell PyBullet where its built-in URDF files are
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load a floor
p.loadURDF("plane.urdf")

# Load a robot
robot_id = p.loadURDF(
    "lego/lego.urdf",
    [0, 0, 1]
)

try:
    while True:
        p.stepSimulation()
        time.sleep(1/240)
finally:
    ("Error")