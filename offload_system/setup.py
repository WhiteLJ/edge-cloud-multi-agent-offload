from setuptools import setup

package_name = 'offload_system'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='DNN推理任务动态卸载系统',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bandwidth_server = offload_system.bandwidth_server:main',
            'cloud_inference = offload_system.cloud_inference:main',
            'central_controller = offload_system.central_controller:main',
            'edge_client = offload_system.edge_client:main',
            'monitor_dashboard = offload_system.monitor_dashboard:main',
        ],
    },
)
