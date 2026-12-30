from glob import glob
import os

from setuptools import setup


package_name = "nav2_inertial_mppi_avoid"


setup(
    name=package_name,
    version="0.0.1",
    package_dir={"": "src"},
    py_modules=[
        "ackermann_converter",
        "avoidance_integration",
        "avoidance_models",
        "cone_board_scan_filter",
        "cone_tracker",
        "corridor_planner",
        "followpath_bridge",
        "inertial_rpp_mppi_followpath",
        "local_avoidance",
        "mission_common",
        "mission_route",
        "race_recovery",
        "side_task_manager",
        "soft_boundary",
        "waypoint_stage_logic",
    ],
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml", "build_workspace.sh", "start_inertial_mppi_avoid.sh"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "scripts"), glob("scripts/*.py")),
        (os.path.join("share", package_name, "src"), glob("src/*.py")),
        (os.path.join("share", package_name, "tests"), glob("tests/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zeros-Crtl",
    maintainer_email="2735527994@qq.com",
    description="Competition inertial Nav2 MPPI avoidance with QR and VLM side tasks.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ackermann_converter = ackermann_converter:main",
            "cone_board_scan_filter = cone_board_scan_filter:main",
            "inertial_rpp_mppi_followpath = inertial_rpp_mppi_followpath:main",
        ],
    },
)
