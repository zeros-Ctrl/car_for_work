from setuptools import setup

package_name = "stage3_state_machine"

setup(
    name=package_name,
    version="0.0.1",
    py_modules=["stage3_state_machine"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name, ["stage3_state_machine.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="root",
    maintainer_email="root@example.com",
    description="Stage3 post-WP8 cruise state machine.",
    license="Apache-2.0",
)
