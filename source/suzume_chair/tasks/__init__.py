"""Package containing task implementations for various robotic environments."""

# Ensure locomotion (and all its submodules like velocity) get imported
from . import locomotion

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##


# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)

