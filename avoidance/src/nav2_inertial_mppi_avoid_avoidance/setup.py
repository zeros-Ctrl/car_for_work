from setuptools import setup

package_name = "nav2_inertial_mppi_avoid_avoidance"

setup(
    name=package_name,
    version="0.0.1",
    py_modules=["cone_board_scan_filter", "local_avoidance", "soft_boundary"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name,
            ["cone_board_scan_filter.py", "local_avoidance.py", "soft_boundary.py"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="root",
    maintainer_email="root@example.com",
    description="Cone and soft-boundary avoidance modules for the competition stack.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "cone_board_scan_filter = cone_board_scan_filter:main",
        ],
    },
)
