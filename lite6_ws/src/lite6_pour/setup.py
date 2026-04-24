from glob import glob
from setuptools import find_packages, setup

package_name = 'lite6_pour'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zong0043',
    maintainer_email='zong0043@umn.edu',
    description='Grasp-and-pour-water task for the UFACTORY Lite6.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'grasp_pour_demo = lite6_pour.grasp_pour_demo:main',
        ],
    },
)
