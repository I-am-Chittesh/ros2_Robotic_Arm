'''
custom wrote kin eqns for the 6-DOF robotic arm.
'''

from setuptools import find_packages, setup

package_name = 'custom_kin'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Chittesh D',
    maintainer_email='iamchitteshd@gmail.com',
    description='Custom FK, Jacobian, DLS IK, and KDL benchmark for the 6-DOF robotic arm.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'verif = custom_kin.verif:main',
            'ik_controller = custom_kin.ik_controller:main',
            'benchmarker = custom_kin.benchmarker:main',
        ],
    },
)
