from setuptools import setup

package_name = "stage2_state_machine"

setup(
    name=package_name,
    version="0.0.1",
    py_modules=["stage2_state_machine"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name, ["stage2_state_machine.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="root",
    maintainer_email="root@example.com",
    description="Stage2 WP2-to-WP8 VLM trigger state machine.",
    license="Apache-2.0",
)
