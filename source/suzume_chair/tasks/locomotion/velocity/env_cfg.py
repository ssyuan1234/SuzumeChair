import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils import configclass


from .velocity_env_cfg import LocomotionVelocityEnvCfg
import suzume_chair.tasks.locomotion.velocity.mdp as mdp

#import suzume_chair.tasks.locomotion.velocity.mdp as mdp

#from locomotion.velocity.velocity_env_cfg import LocomotionVelocityEnvCfg
from suzume_chair_assets import CHAIR_CFG, CHAIR_JOINTS


##
# MDP settings
##import suzume_chair.tasks.locomotion.velocity.mdp as mdp


#
#@configclass
#class CommandsCfg:
#    """Command specifications for the MDP."""
#
#    base_velocity = mdp.UniformVelocityCommandCfg(
#        resampling_time_range=(10.0, 10.0),
#        debug_vis=True,
#        asset_name="robot",
#        heading_command=True,
#        heading_control_stiffness=0.5,
#        rel_standing_envs=0.02,
#        rel_heading_envs=1.0,
#        ranges=mdp.UniformVelocityCommandCfg.Ranges(
#            lin_vel_x=(-0.5, 0.5),
#            lin_vel_y=(-0.25, 0.25),
#            ang_vel_z=(-1.0, 1.0),
#            heading=(-math.pi, math.pi),
#        ),
#    )
#
#


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, 
            params={"asset_cfg": SceneEntityCfg("robot")}
        )


        def __post_init__(self):
            self.enable_corruption = True

    @configclass
    class CriticCfg(PolicyCfg):
        """Observations for critic group."""

        def __post_init__(self):
            self.enable_corruption = False

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=CHAIR_JOINTS,
        scale=0.25,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class RewardsCfg:
    """Reward terms for balance training."""

    alive = RewTerm(func=mdp.alive_bonus, weight=1.0)

    upright = RewTerm(
        func=mdp.upright_bonus,
        params={"asset_cfg": SceneEntityCfg("robot")},
        weight=2.0,
    )

    energy = RewTerm(
        func=mdp.energy_penalty,
        params={"asset_cfg": SceneEntityCfg("robot")},
        weight=-0.002,
    )



@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # terminate if robot falls (base orientation too far from upright)
    fallen = DoneTerm(
        func=mdp.fallen_over,
        params={"asset_cfg": SceneEntityCfg("robot"), "angle_threshold": 1.0},  # rad (~57° tilt)
    )

    # terminate if time runs out (episode length_s)
    time_out = DoneTerm(func=mdp.time_out)


@configclass
class EventsCfg:
    """Configuration for events."""

    pass

@configclass
class CurriculumsCfg:
    """Curriculum terms for the MDP."""

    pass


@configclass
class ChairEnvCfg(LocomotionVelocityEnvCfg):

    pass
    # Policy commands, general walking speed or direction setting, not critical now
#    commands: CommandsCfg = CommandsCfg()

    # Policy observations
    observations: ObservationsCfg = ObservationsCfg()

    # Policy actions
    actions: ActionsCfg = ActionsCfg()

    # Policy rewards
    rewards: RewardsCfg = RewardsCfg()

    # Termination conditions
    terminations: TerminationsCfg = TerminationsCfg()

    # Randomization events
    events: EventsCfg = EventsCfg()

    # Curriculums
    curriculums: CurriculumsCfg = CurriculumsCfg()

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Physics settings
        # 25 Hz override
        self.decimation = 8

        # Scene
        self.scene.robot = CHAIR_CFG.replace(prim_path="{ENV_REGEX_NS}/robot")

