from glob import glob
import os

from setuptools import find_packages, setup


package_name = "nav2_inertial_mppi_avoid"


def collect_src_data_files():
    entries = []
    for dirpath, dirnames, filenames in os.walk("src"):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        py_files = sorted(os.path.join(dirpath, f) for f in filenames if f.endswith(".py"))
        if py_files:
            entries.append((os.path.join("share", package_name, dirpath), py_files))
    return entries


setup(
    name=package_name,
    version="0.0.1",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    py_modules=["inertial_rpp_mppi_followpath"],
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml", "build_workspace.sh", "start_inertial_mppi_avoid.sh"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "scripts"), glob("scripts/*.py")),
        (os.path.join("share", package_name, "tests"), glob("tests/*.py")),
    ] + collect_src_data_files(),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zeros-Crtl",
    maintainer_email="2735527994@qq.com",
    description="Competition inertial Nav2 MPPI avoidance with QR and VLM side tasks.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ackermann_converter = control.ackermann_converter:main",
            "cone_board_scan_filter = avoidance.scan_filter.cone_board_scan_filter:main",
            "inertial_rpp_mppi_followpath = inertial_rpp_mppi_followpath:main",
        ],
    },
)
