// Plugin de la GUI de Gazebo : apaga la escritura de profundidad
// de los materiales de las particulas (el humo de la fuente).
//
// SOLO visualizacion: vive en la GUI, no en el servidor; no toca la fisica ni
// las corridas. Lo carga scripts/ver_corrida.sh.
//
// Por que: cada particula es un cuadrado con una bocanada dibujada; si su
// material escribe profundidad, sus esquinas transparentes "tapan" lo que se
// dibuja despues detras de ellas (la pluma) y aparece un recuadro vacio.
// El SDF del emisor no permite cambiar eso.
#ifndef TESIS_HUMO_SIN_PROFUNDIDAD_HH_
#define TESIS_HUMO_SIN_PROFUNDIDAD_HH_

#include <set>
#include <string>

#include <ignition/gui/Plugin.hh>
#include <ignition/rendering/Scene.hh>

namespace tesis
{
class HumoSinProfundidad : public ignition::gui::Plugin
{
  Q_OBJECT

  public: HumoSinProfundidad();
  public: ~HumoSinProfundidad() override;
  public: void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override;

  protected: bool eventFilter(QObject *_obj, QEvent *_event) override;

  private: void Revisar();
  private: void Recorrer(const ignition::rendering::NodePtr &_nodo);

  private: ignition::rendering::ScenePtr escena;
  private: std::set<std::string> arreglados;
  private: unsigned int cuadro = 0;
};
}
#endif
