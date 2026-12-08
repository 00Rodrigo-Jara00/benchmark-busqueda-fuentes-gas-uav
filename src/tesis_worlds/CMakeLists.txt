cmake_minimum_required(VERSION 3.8)
project(tesis_worlds)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(ignition-transport11 REQUIRED)
find_package(ignition-msgs8 REQUIRED)

# Nodo que republica el viento de ROS 2 como ignition.msgs.Wind.
# Existe porque ros_gz_bridge no soporta ese tipo de mensaje; ver el
# encabezado de src/puente_viento.cpp.
add_executable(puente_viento src/puente_viento.cpp)
target_compile_features(puente_viento PUBLIC cxx_std_17)
ament_target_dependencies(puente_viento rclcpp geometry_msgs)
target_link_libraries(puente_viento
  ignition-transport11::core
  ignition-msgs8::core)
install(TARGETS puente_viento DESTINATION lib/${PROJECT_NAME})

# Los mundos se instalan en share/ para que ign gazebo los resuelva por nombre
# via IGN_GAZEBO_RESOURCE_PATH, en vez de por ruta absoluta al workspace de
# desarrollo. Esto es lo que permite que un tercero replique los experimentos
# sin editar rutas (requisito de reproducibilidad, seccion 4.4 de la propuesta).
install(
  DIRECTORY worlds
  DESTINATION share/${PROJECT_NAME}
)

# Modelos vendorizados (copias locales de modelos de Fuel). Se instalan en un
# directorio PROPIO, separado de worlds/, porque el resolvedor de `model://`
# de Ignition espera que la ruta expuesta CONTENGA a los directorios de modelo:
# para que `model://X3_tesis/...` resuelva, IGN_GAZEBO_RESOURCE_PATH debe
# incluir share/tesis_worlds/models, no el directorio del modelo en si.
# Ver hooks/resource_paths.dsv.in.
install(
  DIRECTORY models
  DESTINATION share/${PROJECT_NAME}
)

# Configuracion del puente ROS 2 <-> Gazebo (ros_gz_bridge, forma YAML).
install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

# Plugin de la GUI de Gazebo que apaga la escritura de profundidad del humo
#: sin el, las esquinas transparentes de cada
# bocanada tapan la pluma dibujada detras ("recuadro vacio"). Solo GUI.
# OJO: CMP0100: sin el, AUTOMOC ignora los .hh y falta el codigo de Q_OBJECT
# (al cargar: "undefined symbol: typeinfo for tesis::HumoSinProfundidad").
cmake_policy(SET CMP0100 NEW)
find_package(ignition-gui6 REQUIRED)
find_package(ignition-rendering6 REQUIRED COMPONENTS ogre2)
find_package(ignition-plugin1 REQUIRED COMPONENTS register)
find_package(Qt5 REQUIRED COMPONENTS Core Quick QuickControls2)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
add_library(HumoSinProfundidad SHARED
  gui/humo_sin_profundidad/HumoSinProfundidad.cc
  gui/humo_sin_profundidad/HumoSinProfundidad.hh
  gui/humo_sin_profundidad/HumoSinProfundidad.qrc)
target_compile_features(HumoSinProfundidad PUBLIC cxx_std_17)
target_include_directories(HumoSinProfundidad PRIVATE
  /usr/include/OGRE-Next /usr/include/OGRE-Next/Hlms/Common)
target_link_libraries(HumoSinProfundidad
  ignition-gui6::ignition-gui6
  ignition-rendering6::ignition-rendering6
  ignition-rendering6::ignition-rendering6-ogre2
  ignition-plugin1::register
  OgreNextMain)
# Ruta para IGN_GUI_PLUGIN_PATH: <install>/lib/tesis_worlds/gui_plugins
install(TARGETS HumoSinProfundidad
  LIBRARY DESTINATION lib/${PROJECT_NAME}/gui_plugins)

# Expone <install>/share/tesis_worlds al buscador de recursos de Ignition.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/resource_paths.dsv.in")

ament_package()
