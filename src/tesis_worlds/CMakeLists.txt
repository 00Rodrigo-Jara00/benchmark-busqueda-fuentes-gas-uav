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

# Expone <install>/share/tesis_worlds al buscador de recursos de Ignition.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/resource_paths.dsv.in")

ament_package()
