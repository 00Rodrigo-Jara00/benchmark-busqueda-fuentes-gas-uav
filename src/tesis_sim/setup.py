import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'tesis_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Los YAML de escenario y protocolo se instalan en share/ para que
        # sean localizables con get_package_share_directory() desde cualquier
        # nodo, y para que queden incluidos tal cual en el paquete publicado.
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Rodrigo Jara-Rodriguez',
    maintainer_email='rodrigojara1014@gmail.com',
    description='Modulo 1 del benchmark: dispersion, sensor quimico virtual, '
                'configuracion de escenarios y semillas deterministas.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Se registran conforme se implementen (pasos 3 y 4 del roadmap E3):
            #   'nodo_dispersion = tesis_sim.nodo_dispersion:main',
            #   'nodo_sensor     = tesis_sim.nodo_sensor:main',
        ],
    },
)
