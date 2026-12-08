#include "HumoSinProfundidad.hh"

#include <OgreHlmsDatablock.h>
#include <OgreHlmsManager.h>
#include <OgreParticleSystem.h>
#include <OgreRoot.h>
#include <OgreSceneNode.h>

#include <ignition/common/Console.hh>
#include <ignition/gui/Application.hh>
#include <ignition/gui/GuiEvents.hh>
#include <ignition/gui/MainWindow.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/rendering/ParticleEmitter.hh>
#include <ignition/rendering/RenderingIface.hh>
#include <ignition/rendering/Visual.hh>
#include <ignition/rendering/ogre2/Ogre2ParticleEmitter.hh>

using namespace tesis;

HumoSinProfundidad::HumoSinProfundidad() = default;
HumoSinProfundidad::~HumoSinProfundidad() = default;

void HumoSinProfundidad::LoadConfig(const tinyxml2::XMLElement *)
{
  if (this->title.empty())
    this->title = "Humo sin profundidad";
  ignition::gui::App()->findChild<ignition::gui::MainWindow *>()
      ->installEventFilter(this);
}

bool HumoSinProfundidad::eventFilter(QObject *_obj, QEvent *_event)
{
  if (_event->type() == ignition::gui::events::Render::kType)
    this->Revisar();
  return QObject::eventFilter(_obj, _event);
}

void HumoSinProfundidad::Revisar()
{
  // Cada ~30 cuadros: las fuentes aparecen al empezar cada corrida.
  if (++this->cuadro % 30 != 0)
    return;
  if (!this->escena)
    this->escena = ignition::rendering::sceneFromFirstRenderEngine();
  if (!this->escena)
    return;

  this->Recorrer(this->escena->RootVisual());
}

void HumoSinProfundidad::Recorrer(const ignition::rendering::NodePtr &_nodo)
{
  if (!_nodo)
    return;
  auto emisor = std::dynamic_pointer_cast<
      ignition::rendering::Ogre2ParticleEmitter>(_nodo);
  if (emisor && emisor->Node())
  {
    Ogre::SceneNode *nodo = emisor->Node();
    for (size_t i = 0; i < nodo->numAttachedObjects(); ++i)
    {
      auto *ps = dynamic_cast<Ogre::ParticleSystem *>(nodo->getAttachedObject(i));
      if (!ps)
        continue;
      const std::string nombre = ps->getMaterialName();
      if (this->arreglados.count(nombre))
        continue;
      Ogre::HlmsManager *hlms = Ogre::Root::getSingleton().getHlmsManager();
      Ogre::HlmsDatablock *db = hlms->getDatablockNoDefault(nombre);
      if (!db)
        continue;
      Ogre::HlmsMacroblock macro = *db->getMacroblock();
      macro.mDepthWrite = false;
      db->setMacroblock(macro);
      this->arreglados.insert(nombre);
      ignmsg << "[HumoSinProfundidad] depth write apagado en [" << nombre
             << "] (" << emisor->Name() << ")" << std::endl;
    }
  }
  auto visual = std::dynamic_pointer_cast<ignition::rendering::Visual>(_nodo);
  if (!visual)
    return;
  for (unsigned int c = 0; c < visual->ChildCount(); ++c)
    this->Recorrer(visual->ChildByIndex(c));
}

IGNITION_ADD_PLUGIN(tesis::HumoSinProfundidad, ignition::gui::Plugin)
