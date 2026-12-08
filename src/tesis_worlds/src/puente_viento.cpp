// puente_viento — republica el viento de ROS 2 en Gazebo.
//
// Por que existe
// --------------
// `ros_gz_bridge` NO soporta `ignition.msgs.Wind` (verificado
// sobre los simbolos de la biblioteca). Hasta ahora el viento se publicaba con
// el CLI `ign topic -p`, que cuesta ~0,7 s por llamada porque rehace el
// discovery cada vez. Alcanzaba para el Mapa 1 (viento constante: se publica
// una vez) pero NO para los Mapas 2 y 3, cuyo viento es un proceso de
// Ornstein-Uhlenbeck que cambia en cada ciclo de control (10 Hz).
//
// Este nodo mantiene UN publicador de ign-transport vivo, asi que el costo por
// mensaje baja a microsegundos.
//
// Contrato
// --------
//   ROS  /tesis/viento           geometry_msgs/Vector3Stamped  (entrada)
//        vector = velocidad del viento en m/s, marco del mundo de Gazebo.
//   GZ   /world/<mundo>/wind     ignition.msgs.Wind            (salida)
//   ROS  /tesis/viento/aplicado  geometry_msgs/Vector3Stamped  (eco)
//
// OJO: El ECO es lo que preserva el lock-step. UAVEnv avanza la fisica paso a
// paso y, actualmente, dos corridas con la misma semilla dan
// trayectorias identicas bit a bit. Si el viento llegara a Gazebo "cuando
// pueda", a veces se aplicaria en este ciclo y a veces en el siguiente, y el
// determinismo se perderia. Por eso quien publica ESPERA el eco antes de pedir
// pasos de fisica, y este nodo solo lo emite despues de haber entregado el
// mensaje a un publicador de Gazebo que YA tiene suscriptor (el sistema
// WindEffects del mundo). Sin suscriptor no hay eco: el que publica reintenta.

#include <memory>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <ignition/msgs/wind.pb.h>
#include <ignition/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>

using geometry_msgs::msg::Vector3Stamped;

class PuenteViento : public rclcpp::Node
{
public:
  PuenteViento()
  : Node("puente_viento")
  {
    const auto mundo = declare_parameter<std::string>("mundo", "");
    if (mundo.empty()) {
      throw std::runtime_error(
              "falta el parametro 'mundo' (p. ej. --ros-args -p mundo:=mapa_2)");
    }
    topico_gz_ = "/world/" + mundo + "/wind";
    pub_gz_ = nodo_gz_.Advertise<ignition::msgs::Wind>(topico_gz_);
    if (!pub_gz_) {
      throw std::runtime_error("no se pudo anunciar " + topico_gz_);
    }

    // Confiable y con cola: un mensaje de viento perdido es un ciclo con el
    // viento equivocado.
    const auto qos = rclcpp::QoS(10).reliable();
    eco_ = create_publisher<Vector3Stamped>("/tesis/viento/aplicado", qos);
    sub_ = create_subscription<Vector3Stamped>(
      "/tesis/viento", qos,
      [this](const Vector3Stamped::SharedPtr msg) {alRecibir(*msg);});

    RCLCPP_INFO(get_logger(), "/tesis/viento -> %s", topico_gz_.c_str());
  }

private:
  void alRecibir(const Vector3Stamped & msg)
  {
    // OJO: Un publicador de ign-transport recien creado tarda en descubrir a
    // sus suscriptores, y lo que publique antes se pierde SIN error. Mientras
    // no haya conexion no se publica ni se emite eco.
    if (!pub_gz_.HasConnections()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "%s aun sin suscriptor (¿corre el mundo?); se descarta el mensaje",
        topico_gz_.c_str());
      return;
    }
    ignition::msgs::Wind viento;
    auto * v = viento.mutable_linear_velocity();
    v->set_x(msg.vector.x);
    v->set_y(msg.vector.y);
    v->set_z(msg.vector.z);
    viento.set_enable_wind(true);
    pub_gz_.Publish(viento);
    eco_->publish(msg);
  }

  ignition::transport::Node nodo_gz_;
  ignition::transport::Node::Publisher pub_gz_;
  std::string topico_gz_;
  rclcpp::Publisher<Vector3Stamped>::SharedPtr eco_;
  rclcpp::Subscription<Vector3Stamped>::SharedPtr sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PuenteViento>());
  rclcpp::shutdown();
  return 0;
}
