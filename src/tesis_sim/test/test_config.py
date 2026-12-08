"""Tests del esquema de configuracion y sus invariantes.

Estos tests protegen decisiones de diseño que, de romperse, producirian
resultados experimentales silenciosamente invalidos: grilla no entera,
rho_obs mal reportado, Omega_free inconexo o u=0 en la Ecuacion 7.
"""

import dataclasses

import pytest

from tesis_sim.config import (
    ErrorDeConfiguracion,
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
    componentes_conexas,
    occupancy_grid,
)

MAPAS = ['mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml']


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


def test_entorno_comun_define_grilla_30x30(entorno):
    assert entorno.dominio.n_celdas == (30, 30)
    assert entorno.dominio.limites_gazebo == (-30.0, 30.0, -30.0, 30.0)


def test_conversion_de_coordenadas(entorno):
    """La esquina de Omega en Gazebo es el origen de la formalizacion."""
    assert entorno.dominio.a_coordenadas_formales((-30.0, -30.0)) == (0.0, 0.0)
    assert entorno.dominio.a_coordenadas_formales((30.0, 30.0)) == (60.0, 60.0)


def test_topicos_del_uav_conservan_la_convencion_verificada(entorno):
    """Los nombres se verificaron en consola con `ign gazebo -v 3`.

    MulticopterVelocityControl arma sus topicos a mano SIN barra inicial;
    OdometryPublisher si aplica scope de modelo.
    """
    topicos = entorno.uav.topicos
    assert not topicos['enable'].startswith('/')
    assert not topicos['cmd_twist'].startswith('/')
    assert topicos['odometria'].startswith('/model/')


def test_el_controlador_no_tiene_watchdog(entorno):
    """El controlador no se detiene solo: hay que publicar parada explicita."""
    assert entorno.uav.requiere_enable is True
    assert entorno.uav.tiene_watchdog is False
    assert entorno.simulacion.reset_por_servicio_es_seguro is False


@pytest.mark.parametrize('nombre', MAPAS)
def test_cada_mapa_carga_y_valida(nombre, entorno):
    escenario = cargar_escenario(nombre, entorno)
    assert escenario.id in (1, 2, 3)
    assert escenario.viento.u > 0


def test_mapa_1_no_tiene_obstaculos(entorno):
    """Propuesta seccion 5.1: el Mapa 1 es un espacio abierto sin obstaculos.

    Este test es la salvaguarda contra la confusion original, en que
    busqueda_v3.sdf (con 3 obstaculos) se trataba como Mapa 1.
    """
    escenario = cargar_escenario('mapa_1.yaml', entorno)
    assert escenario.obstaculos == []
    assert escenario.densidad_real(entorno.dominio) == 0.0
    assert escenario.viento.modelo == 'uniforme'


def test_dificultad_es_monotona_creciente(entorno):
    """rho_obs, viento y ruido deben crecer de mapa 1 a 3."""
    escenarios = [cargar_escenario(n, entorno) for n in MAPAS]
    densidades = [e.densidad_real(entorno.dominio) for e in escenarios]
    vientos = [e.viento.u for e in escenarios]
    ruidos = [e.sensor.sigma_n for e in escenarios]
    turbulencias = [e.viento.sigma_u for e in escenarios]
    for serie, nombre in ((densidades, 'rho_obs'), (vientos, 'viento.u'),
                          (ruidos, 'sigma_n'), (turbulencias, 'sigma_u')):
        assert serie == sorted(serie), f'{nombre} no crece de forma monotona: {serie}'
        assert serie[0] < serie[-1], f'{nombre} no aumenta entre mapa 1 y 3'


@pytest.mark.parametrize('nombre', MAPAS)
def test_omega_free_es_conexo(nombre, entorno):
    """Celdas libres inalcanzables sesgarian la cobertura de muestreo (Ec. 8)."""
    escenario = cargar_escenario(nombre, entorno)
    componentes, libres = componentes_conexas(escenario, entorno.dominio)
    assert componentes == 1, f'{nombre}: Omega_free tiene {componentes} componentes'
    assert libres > 0


@pytest.mark.parametrize('nombre', MAPAS)
def test_occupancy_grid_es_coherente_con_la_densidad(nombre, entorno):
    escenario = cargar_escenario(nombre, entorno)
    grid = occupancy_grid(escenario, entorno.dominio)
    assert grid.shape == entorno.dominio.n_celdas
    # La grilla usa criterio conservador (cualquier solape ocupa la celda),
    # asi que la fraccion ocupada nunca puede quedar por debajo de rho_obs.
    fraccion = grid.mean()
    assert fraccion >= escenario.densidad_real(entorno.dominio) - 1e-9


@pytest.mark.parametrize('nombre', MAPAS)
def test_los_obstaculos_bloqueantes_cruzan_el_plano_de_vuelo(nombre, entorno):
    """Coherencia de la clasificacion, en ambos sentidos.

    Antes, este test exigia que TODOS los obstaculos fueran mas altos
    que la altitud de vuelo. Ahora conviven dos clases, asi que lo
    que se fija es que cada obstaculo caiga del lado que le corresponde.
    """
    escenario = cargar_escenario(nombre, entorno)
    z_vuelo = entorno.dominio.altitud_vuelo
    for obstaculo in escenario.obstaculos_bloqueantes(entorno.dominio):
        assert obstaculo.altura > z_vuelo
    for obstaculo in escenario.obstaculos_sobrevolables(entorno.dominio):
        assert obstaculo.altura <= z_vuelo
    for obstaculo in escenario.obstaculos:
        # El origen de un cuerpo SDF es su centro geometrico: sin esto el
        # obstaculo quedaria medio enterrado en el suelo.
        assert obstaculo.pose_z == obstaculo.altura / 2.0


def test_los_mapas_2_y_3_tienen_obstaculos_sobrevolables(entorno):
    """Fija que existan, y que el Mapa 1 no los tenga.

    El Mapa 1 es el escenario de REFERENCIA: espacio abierto, sin obstaculos de
    ninguna clase. Meterle uno sobrevolable lo dejaria de ser.
    """
    assert cargar_escenario('mapa_1.yaml', entorno).obstaculos == []
    for nombre in ('mapa_2.yaml', 'mapa_3.yaml'):
        escenario = cargar_escenario(nombre, entorno)
        assert len(escenario.obstaculos_sobrevolables(entorno.dominio)) >= 2, (
            f'{nombre}: se esperaban al menos dos obstaculos sobrevolables.')


@pytest.mark.parametrize('nombre', MAPAS)
def test_la_pluma_alcanza_la_altitud_de_vuelo(nombre, entorno):
    """La pluma debe difundir hasta el plano de vuelo dentro de Omega.

    Si sigma_z fuera pequeño frente a la separacion vertical entre la fuente y
    la altitud de vuelo, el UAV leeria practicamente cero en todo Omega y el
    benchmark no mediria nada.

    NOTA: este test es un proxy barato sobre los parametros del YAML,
    no una medicion del campo. Antes se lo habia acompañado de la afirmacion
    de que con la fuente a ras de suelo la pluma NO alcanzaria el plano de
    vuelo; el barrido numerico refuto esa afirmacion (con h=0 el
    27.3% del dominio es detectable). La verificacion rigurosa, hecha sobre el
    campo real, vive ahora en ``test_dispersion.py``.
    """
    escenario = cargar_escenario(nombre, entorno)
    separacion = entorno.dominio.altitud_vuelo - escenario.fuente.altura
    _, sigma_z = escenario.dispersion.sigma(30.0)
    assert sigma_z >= separacion / 1.5, (
        f'{nombre}: a 30 m aguas abajo sigma_z={sigma_z:.2f} m no cubre la '
        f'separacion vertical de {separacion:.2f} m; la pluma no llegaria al '
        'plano de vuelo.')


@pytest.mark.parametrize('nombre', MAPAS)
def test_la_fuente_no_puede_estar_en_el_plano_de_vuelo(nombre, entorno):
    """Con H = altitud de vuelo el campo diverge sobre el eje de la pluma.

    El eje de la pluma quedaria contenido en el plano de medicion, donde el
    termino vertical vale 1 y la amplitud Q/(2*pi*u*sy*sz) diverge al acercarse
    a la fuente. Medido: C(x*)/c_ref pasa de ~1 a ~8.5e4 al
    llevar H de 0 a 10 m.
    """
    escenario = cargar_escenario(nombre, entorno)
    assert escenario.fuente.altura < entorno.dominio.altitud_vuelo

    invalida = dataclasses.replace(escenario.fuente,
                                   altura=entorno.dominio.altitud_vuelo)
    with pytest.raises(ErrorDeConfiguracion, match='altitud_vuelo'):
        invalida.validar(entorno.dominio)


def test_protocolo_carga_y_valida(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    assert protocolo.reps_formal >= 30
    assert protocolo.reps_piloto == 5
    assert len(protocolo.estrategias) == 6
    assert protocolo.multiplicadores_ruido[0] == 1.0


def test_delta_de_convergencia_supera_el_lado_de_celda(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    assert protocolo.delta > entorno.dominio.delta


def test_conteo_de_corridas_con_y_sin_la_regla_de_ruido(entorno):
    """La regla de ruido evita 540 corridas formales sin perder informacion."""
    protocolo = cargar_protocolo('protocolo.yaml', entorno)

    # 3 inteligentes x 3 mapas x 3 niveles x 30 = 810
    # 3 baselines    x 3 mapas x 1 nivel  x 30 = 270
    assert protocolo.total_corridas('formal') == 1080
    assert protocolo.total_corridas('piloto') == 180

    sin_regla = dataclasses.replace(protocolo, ruido_solo_con_sensor=False)
    assert sin_regla.total_corridas('formal') == 1620


def test_subexperimento_downwash_suma_315_y_E6_queda_en_1575(entorno):
    """El costo del downwash acordado el 2026-09-05: +25 % sobre la matriz
    principal. Si alguien lo cruza con los tres niveles de ruido (+100 %) o
    lo extiende a las tradicionales, este test lo hace visible."""
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    # 3 inteligentes x 3 mapas x 1 nivel x 30 = 270 (+45 de piloto)
    assert protocolo.total_corridas_downwash('formal') == 270
    assert protocolo.total_corridas_downwash('piloto') == 45
    total = (protocolo.total_corridas('formal') + protocolo.total_corridas('piloto')
             + protocolo.total_corridas_downwash('formal')
             + protocolo.total_corridas_downwash('piloto'))
    assert total == 1575


def test_downwash_solo_en_niveles_con_gemela_en_la_matriz_principal(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    raro = dataclasses.replace(protocolo, downwash_niveles=(1.7,))
    with pytest.raises(ErrorDeConfiguracion, match='pareo'):
        raro.validar(entorno.dominio)


@pytest.mark.parametrize('nombre', MAPAS)
def test_muestras_max_es_t_max_por_f_s(nombre, entorno):
    """`muestras_max` cuenta lecturas del SENSOR, no pasos de grilla (antes se
    llamaba `pasos_max` e inducia a confundirlos)."""
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    escenario = cargar_escenario(nombre, entorno)
    assert protocolo.muestras_max == round(protocolo.t_max * escenario.sensor.f_s)


@pytest.mark.parametrize('nombre', MAPAS)
def test_con_t_max_conserva_muestras_max_igual_t_max_por_f_s(nombre, entorno):
    """Estudio de t_max: alargar el presupuesto no rompe la coherencia
    con el sensor ni toca el resto del protocolo."""
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    escenario = cargar_escenario(nombre, entorno)
    largo = protocolo.con_t_max(900)
    assert largo.t_max == 900.0
    assert largo.muestras_max == round(900 * escenario.sensor.f_s)
    assert dataclasses.replace(largo, t_max=protocolo.t_max,
                               muestras_max=protocolo.muestras_max) == protocolo
    assert protocolo.t_max != 900.0          # el original no cambia


def test_t_max_congelado_en_300_s(entorno):
    """Calibrado y congelado el 08/10. Si este test falla,
    alguien cambio el presupuesto de la fase formal sin decision registrada."""
    assert cargar_protocolo('protocolo.yaml', entorno).t_max == 300.0


def test_delta_congelado_en_3_m(entorno):
    """Fijado a priori y congelado el 09/10. Si este test
    falla, alguien cambio el radio de exito sin decision registrada."""
    assert cargar_protocolo('protocolo.yaml', entorno).delta == 3.0


def test_con_t_max_rechaza_no_positivo(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    with pytest.raises(ErrorDeConfiguracion):
        protocolo.con_t_max(0)


def test_baselines_solo_corren_en_el_nivel_nominal(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    for estrategia in protocolo.estrategias:
        niveles = protocolo.niveles_para(estrategia)
        if estrategia.usa_sensor:
            assert len(niveles) == len(protocolo.multiplicadores_ruido)
        else:
            assert niveles == (0,)


def test_todas_las_familias_de_la_rsl_estan_representadas(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    familias = {e.familia for e in protocolo.estrategias if e.familia}
    assert familias == {
        'Bio-inspirado/Heuristico',
        'Aprendizaje por Refuerzo Profundo',
        'Cobertura/IPP',
    }
    referencias = [e for e in protocolo.estrategias
                   if e.es_referencia_estado_del_arte]
    assert len(referencias) == 1 and referencias[0].id == 'kld_clustering'


# --- Validaciones que deben fallar ------------------------------------------

def test_rechaza_viento_nulo(entorno, tmp_path):
    """u=0 hace diverger la Ecuacion 7 (u esta en el denominador)."""
    from tesis_sim.config import Viento
    viento = Viento('uniforme', u=0.0, direccion=0.0, sigma_u=0.0,
                    sigma_direccion=0.0, tau_correlacion=0.0, aplicar_a_uav=True)
    with pytest.raises(ErrorDeConfiguracion, match='denominador'):
        viento.validar()


def test_rechaza_grilla_no_entera(entorno):
    dominio = dataclasses.replace(entorno.dominio, delta=7.0)
    with pytest.raises(ErrorDeConfiguracion, match='multiplo entero'):
        dominio.validar()


def test_rechaza_turbulencia_en_viento_uniforme():
    from tesis_sim.config import Viento
    viento = Viento('uniforme', u=2.0, direccion=0.0, sigma_u=0.5,
                    sigma_direccion=0.0, tau_correlacion=1.0, aplicar_a_uav=True)
    with pytest.raises(ErrorDeConfiguracion, match='incompatible'):
        viento.validar()


def test_acepta_obstaculo_mas_bajo_que_la_altitud_de_vuelo(entorno):
    """Los obstaculos sobrevolables son legitimos, no un error.

    Antes se rechazaban con el argumento de que "no generarian sombra quimica".
    Era falso: la pluma se emite a ras de suelo (H=0), asi que su masa vive
    justamente donde un obstaculo bajo la perturba. Lo que un obstaculo bajo no
    hace es estorbar la NAVEGACION, y de ahi que se lo excluya de rho_obs.
    """
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    bajo = dataclasses.replace(escenario.obstaculos[0], altura=4.0)
    con_bajo = dataclasses.replace(
        escenario, obstaculos=[bajo] + list(escenario.obstaculos[1:]))
    # Baja rho_obs porque el obstaculo deja de contar: hay que declararlo.
    con_bajo = dataclasses.replace(
        con_bajo, densidad_objetivo=con_bajo.densidad_real(entorno.dominio))
    con_bajo.validar(entorno.dominio, uav=entorno.uav)   # no debe lanzar


def test_rechaza_obstaculo_de_altura_nula(entorno):
    """MUTACION: un obstaculo de altura 0 no existe para nadie."""
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    nulo = dataclasses.replace(escenario.obstaculos[0], altura=0.0)
    with pytest.raises(ErrorDeConfiguracion, match='altura'):
        nulo.validar()


def test_los_sobrevolables_no_cuentan_en_rho_obs(entorno):
    """rho_obs mide cuanto estorba el escenario a la NAVEGACION.

    Si contara obstaculos que el UAV sobrevuela, la tesis reportaria una
    dificultad que no existe.
    """
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    rho_original = escenario.densidad_real(entorno.dominio)
    n_sobrevolables = len(escenario.obstaculos_sobrevolables(entorno.dominio))

    # obstaculos[0] es bloqueante; al bajarlo debe salir de rho_obs.
    assert escenario.obstaculos[0].bloquea_navegacion(entorno.dominio.altitud_vuelo)
    bajo = dataclasses.replace(escenario.obstaculos[0], altura=4.0)
    con_bajo = dataclasses.replace(
        escenario, obstaculos=[bajo] + list(escenario.obstaculos[1:]))

    esperado = rho_original - escenario.obstaculos[0].area / (60.0 * 60.0)
    assert con_bajo.densidad_real(entorno.dominio) == pytest.approx(esperado)
    assert (len(con_bajo.obstaculos_sobrevolables(entorno.dominio))
            == n_sobrevolables + 1)


def test_los_sobrevolables_no_ocupan_celdas_de_omega_free(entorno):
    """|C_free| es el denominador de la cobertura (Ec. 8).

    Contar como ocupadas celdas que el UAV puede sobrevolar sesgaria la
    cobertura AL ALZA para las seis estrategias por igual, en silencio.
    """
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    _, libres_original = componentes_conexas(escenario, entorno.dominio)

    bajo = dataclasses.replace(escenario.obstaculos[0], altura=4.0)
    con_bajo = dataclasses.replace(
        escenario, obstaculos=[bajo] + list(escenario.obstaculos[1:]))
    _, libres_con_bajo = componentes_conexas(con_bajo, entorno.dominio)

    assert libres_con_bajo > libres_original, (
        'bajar un obstaculo por debajo de la altitud de vuelo debe LIBERAR '
        'celdas de Omega_free.')


def test_la_altura_limite_no_bloquea(entorno):
    """Un obstaculo de exactamente la altitud de vuelo NO bloquea.

    Fija el borde de la comparacion (estricta, no >=), que es justo el caso en
    que un error de un signo pasaria desapercibido.
    """
    from tesis_sim.config import Obstaculo
    z = entorno.dominio.altitud_vuelo
    justo = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=z, dim=(4.0, 4.0))
    apenas = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=z + 0.01,
                       dim=(4.0, 4.0))
    assert not justo.bloquea_navegacion(z)
    assert apenas.bloquea_navegacion(z)


def test_rechaza_densidad_declarada_incorrecta(entorno):
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    roto = dataclasses.replace(escenario, densidad_objetivo=0.50)
    with pytest.raises(ErrorDeConfiguracion, match='densidad real'):
        roto.validar(entorno.dominio)


def test_rechaza_menos_de_30_repeticiones(entorno):
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    roto = dataclasses.replace(protocolo, reps_formal=10)
    with pytest.raises(ErrorDeConfiguracion, match='minimo de 30'):
        roto.validar(entorno.dominio)


# ---------------------------------------------------------------------------
# Viento fisico sobre el UAV
#
# Estos tests protegen la calibracion de k_arrastre_uav, el parametro que
# traduce velocidad de viento a fuerza sobre el X3 en Gazebo. Lo que esta en
# juego si se rompen: un k demasiado chico convierte `aplicar_a_uav: true` en
# letra muerta (el escenario declara una perturbacion que no ocurre) y uno
# demasiado grande deja al UAV sin poder remontar el viento, con lo que las
# seis estrategias fracasan por igual y la comparacion pierde sentido.
# ---------------------------------------------------------------------------

# Constante del criterio de calibracion, documentado en mapa_1.yaml:
#   k = 0.5 * rho * C_d * A / m * u,  con rho=1.225, C_d=1.1, A=0.052, m=1.52
COEFICIENTE_ARRASTRE_POR_U = 0.5 * 1.225 * 1.1 * 0.052 / 1.52


@pytest.mark.parametrize('archivo', MAPAS)
def test_k_arrastre_sigue_el_criterio_de_arrastre_cuadratico(entorno, archivo):
    """k debe igualar el arrastre real a la velocidad NOMINAL de cada mapa.

    El plugin de Gazebo es lineal en la velocidad relativa y el arrastre real es
    cuadratico: un modelo lineal solo puede igualar a uno cuadratico en UN punto
    de operacion, y el criterio del benchmark es que ese punto sea la velocidad
    nominal de viento del mapa. De ahi que cada mapa tenga su propio k: es lo
    que preserva la ley cuadratica ENTRE mapas.
    """
    escenario = cargar_escenario(archivo, entorno)
    esperado = COEFICIENTE_ARRASTRE_POR_U * escenario.viento.u
    assert escenario.viento.k_arrastre_uav == pytest.approx(esperado, abs=5e-4), (
        f'{archivo}: k={escenario.viento.k_arrastre_uav} no corresponde al '
        f'criterio k=0.02305*u para u={escenario.viento.u} (esperado '
        f'{esperado:.4f}).')


def test_k_crece_con_el_viento_entre_mapas(entorno):
    """Un k comun a los tres mapas subestimaria el arrastre del mapa ventoso."""
    ks = [cargar_escenario(a, entorno).viento.k_arrastre_uav for a in MAPAS]
    assert ks[0] < ks[1] < ks[2]
    # La razon entre k debe ser la razon entre velocidades nominales (2/4/6).
    assert ks[2] / ks[0] == pytest.approx(3.0, rel=0.02)


@pytest.mark.parametrize('archivo', MAPAS)
def test_el_uav_puede_remontar_el_viento_en_los_tres_mapas(entorno, archivo):
    """Cota necesaria de resolubilidad: k*(u+v_max) < presupuesto del control.

    Si se viola, el UAV no puede avanzar contra el viento y NINGUNA estrategia
    puede resolver el escenario. El modo de falla no lanza ninguna excepcion en
    Gazebo — el UAV solo deriva aguas abajo — asi que se verifica aqui.
    """
    from tesis_sim.config import Escenario
    escenario = cargar_escenario(archivo, entorno)
    a_viento = (escenario.viento.k_arrastre_uav
                * (escenario.viento.u + entorno.uav.velocidad_max_horizontal))
    assert a_viento < Escenario.ACELERACION_MAX_CONTROLADOR, (
        f'{archivo}: el viento exige {a_viento:.3f} m/s^2 y el controlador '
        f'dispone de {Escenario.ACELERACION_MAX_CONTROLADOR}.')


def test_rechaza_k_que_deja_al_uav_sin_remontar_el_viento(entorno):
    """MUTACION: se inyecta el k que la cota descarta y debe fallar.

    Sin este test, el invariante de arriba podria estar comprobando una
    condicion que ningun valor viola nunca — es decir, no comprobando nada.
    """
    escenario = cargar_escenario('mapa_3.yaml', entorno)
    # k=0.30 con la rafaga p99 (10,3 m/s) y v_max=2 exige 3,7 m/s^2, mas de
    # la mitad de los 4,0 disponibles.
    viento_roto = dataclasses.replace(escenario.viento, k_arrastre_uav=0.30)
    roto = dataclasses.replace(escenario, viento=viento_roto)
    with pytest.raises(ErrorDeConfiguracion, match='rafagas vencen al controlador'):
        roto.validar(entorno.dominio, uav=entorno.uav)


def test_rechaza_viento_sobre_el_uav_sin_arrastre(entorno):
    """MUTACION: `aplicar_a_uav: true` con k=0 es una declaracion sin efecto."""
    escenario = cargar_escenario('mapa_1.yaml', entorno)
    viento_roto = dataclasses.replace(escenario.viento, k_arrastre_uav=0.0)
    with pytest.raises(ErrorDeConfiguracion, match='k_arrastre_uav'):
        viento_roto.validar()


def test_la_cota_no_se_evalua_si_el_viento_no_empuja_al_uav(entorno):
    """Con aplicar_a_uav=false el escenario es valido aunque k sea enorme.

    Deja explicito que la cota es una propiedad del ACOPLE viento-UAV y no del
    viento en si: si el viento solo dobla la pluma, k no significa nada.
    """
    escenario = cargar_escenario('mapa_3.yaml', entorno)
    viento_sin_acople = dataclasses.replace(
        escenario.viento, aplicar_a_uav=False, k_arrastre_uav=99.0)
    sin_acople = dataclasses.replace(escenario, viento=viento_sin_acople)
    sin_acople.validar(entorno.dominio, uav=entorno.uav)   # no debe lanzar


# ---------------------------------------------------------------------------
# Cota de resolubilidad ante rafagas
# ---------------------------------------------------------------------------

def test_con_el_presupuesto_viejo_el_mapa_3_se_rechaza(entorno, monkeypatch):
    """Con 2,0 m/s^2 la cota NOMINAL dejaba pasar el Mapa 3, pero su rafaga
    p99 (10,3 m/s) consumia el 85 % del presupuesto y el X3 perdia el control
    (medido: hasta 5,3 m de desvio sosteniendo un punto). La cota por rafagas
    tiene que rechazarlo."""
    from tesis_sim.config import Escenario
    monkeypatch.setattr(Escenario, 'ACELERACION_MAX_CONTROLADOR', 2.0)
    with pytest.raises(ErrorDeConfiguracion, match='rafagas'):
        cargar_escenario('mapa_3.yaml', entorno)
    # Los Mapas 1 y 2 si cabian con 2,0: la cota no es indiscriminada.
    cargar_escenario('mapa_1.yaml', entorno)
    cargar_escenario('mapa_2.yaml', entorno)


@pytest.mark.parametrize('nombre', MAPAS)
def test_la_rafaga_p99_deja_margen_para_maniobrar(nombre, entorno):
    escenario = cargar_escenario(nombre, entorno)
    v = escenario.viento
    uso = (v.k_arrastre_uav * (v.u_percentil(escenario.PERCENTIL_RAFAGA)
                               + entorno.uav.velocidad_max_horizontal)
           / escenario.ACELERACION_MAX_CONTROLADOR)
    assert uso <= escenario.FRACCION_RAFAGA


@pytest.mark.parametrize('nombre', MAPAS)
def test_punto_de_despegue_despejado_y_coincide_con_el_sdf(nombre, entorno):
    """El X3 despega en ``punto_despegue`` en cada reset.

    En un servidor nuevo cae hasta el suelo antes de volar: encima de un
    obstaculo (aunque sea sobrevolable) quedaria inmovil. Y es la pose de
    aparicion del SDF, asi que debe estar dentro de Omega en los tres mapas.
    """
    escenario = cargar_escenario(nombre, entorno)
    dom = entorno.dominio
    xd, yd = dom.punto_despegue
    assert dom.contiene((xd, yd))
    assert not any(o.intersecta_celda(xd, yd, dom.LADO_DESPEGUE_LIBRE)
                   for o in escenario.obstaculos)


def test_rechaza_obstaculo_sobre_el_punto_de_despegue(entorno):
    """MUTACION: un obstaculo bajo (sobrevolable) sobre el despegue es justo
    la falla de planta observada en Gazebo; tiene que rechazarse."""
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    xd, yd = entorno.dominio.punto_despegue
    bajo = dataclasses.replace(escenario.obstaculos[-1], centro=(xd, yd))
    malo = dataclasses.replace(
        escenario, obstaculos=list(escenario.obstaculos[:-1]) + [bajo])
    with pytest.raises(ErrorDeConfiguracion, match='punto de despegue'):
        malo.validar(entorno.dominio, uav=entorno.uav, tolerancia_densidad=1.0)


def test_distancia_fuera_de_omega(entorno):
    dom = entorno.dominio
    x_min, x_max, y_min, y_max = dom.limites_gazebo
    assert dom.distancia_fuera((0.0, 0.0)) == 0.0
    assert dom.distancia_fuera((x_max, y_min)) == 0.0          # el borde es Omega
    assert dom.distancia_fuera((x_max + 3.0, 0.0)) == pytest.approx(3.0)
    assert dom.distancia_fuera((0.0, y_min - 359.0)) == pytest.approx(359.0)
    assert dom.distancia_fuera((x_min - 3.0, y_max + 4.0)) == pytest.approx(5.0)


def test_el_corte_al_llegar_viene_encendido_y_no_se_lee_del_yaml():
    """La formal corta al entrar en delta (restriccion (ii) de la Ec. 2). Solo
    el experimento adicional lo apaga, y por codigo, no por YAML."""
    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    assert protocolo.corte_al_llegar is True
    sin = protocolo.sin_corte()
    assert sin.corte_al_llegar is False
    assert dataclasses.replace(sin, corte_al_llegar=True) == protocolo


def test_los_campos_descriptivos_no_se_pueden_contradecir():
    """Auditoria: viento_no_estacionario y guardar_* no controlan nada; si
    se cambian, la configuracion se rechaza en vez de ignorarlos en silencio."""
    comun = cargar_entorno_comun()
    esc = cargar_escenario('mapa_2.yaml', comun)
    mal = dataclasses.replace(
        esc, dispersion=dataclasses.replace(esc.dispersion, viento_no_estacionario=False))
    with pytest.raises(ErrorDeConfiguracion):
        mal.validar(comun.dominio)
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    for campo in ('guardar_trayectoria', 'guardar_mediciones'):
        with pytest.raises(ErrorDeConfiguracion):
            dataclasses.replace(protocolo, **{campo: False}).validar(comun.dominio)


def test_velocidades_maximas_congeladas(entorno):
    """Decision del autor: 2,0 / 1,0 m/s, con los que corrieron la
    piloto, la formal y el entrenamiento del DQN. Cambiarlos invalida todo."""
    assert entorno.uav.velocidad_max_horizontal == 2.0
    assert entorno.uav.velocidad_max_vertical == 1.0
