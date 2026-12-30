from glob import glob
import os

from setuptools import setup


package_name = "nav2_inertial_mppi_avoid"


def existing(paths):
    return [path for path in paths if os.path.exists(path)]


setup(
    name=package_name,
    version="0.0.1",
    py_modules=[
        "ackermann_converter",
        "apply_mppi_terminal_path_mode",
        "inertial_rpp_mppi_followpath",
    ],
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name,
            existing([
                "ackermann_converter.py",
                "apply_mppi_terminal_path_mode.py",
                "collision_monitor.yaml",
                "inertial_mppi_avoid.launch.py",
                "inertial_rpp_mppi_followpath.py",
                "lslidar_n10_uart.yaml",
                "nav2_params.yaml",
                "qr_bringup.launch.py",
                "build_split_workspaces.sh",
                "start_inertial_mppi_avoid.sh",
                "vlm_bringup.launch.py",
            ]),
        ),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "tests"), glob("tests/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="root",
    maintainer_email="root@example.com",
    description="Competition inertial Nav2 MPPI avoidance with QR and VLM side tasks.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "inertial_rpp_mppi_followpath = inertial_rpp_mppi_followpath:main",
        ],
    },
)
