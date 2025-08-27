import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

CHAIR_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=f"/home/steve/ChairRL/ChairRL/source/ChairRL/ChairRL/robots/chair.usd"),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.0,
            "joint3": 0.0,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
        rot=(1.0,0.0,0.0,0.0)
    ),
    actuators={"leg_acts": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], damping = 0.01, stiffness=40.0)},
    )

CHAIR_JOINTS=[
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            ]




