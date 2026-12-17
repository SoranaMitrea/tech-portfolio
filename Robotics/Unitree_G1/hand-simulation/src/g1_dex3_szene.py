#!/usr/bin/env python3
# g1_dex3_szene.py
#
# Stufe 2 und 3: Szene mit Tisch und Referenzobjekt RO-01 fuer die Dex3-Hand des G1.
# Stufe 3: Ablauf UC-01 mit Heben (Greifen, 0,20 m heben, halten, absenken, absetzen, oeffnen).
#
#   Steuerprogramm  --HandCmd_-->  Bruecke  --Moment-->  MuJoCo (Szene)
#   Steuerprogramm  <--HandState_--  Bruecke  <--q, dq, Moment--  MuJoCo (Szene)
#
# Die Bruecke (Klasse Hand) kommt unveraendert aus g1_dex3_bruecke.py.
# Beide Dateien muessen im selben Ordner liegen.
#
# Szene:
#   - Rumpf, Beine und Arm bleiben in der Ausgangspose des Modells festgehalten
#     (Arm waagerecht nach vorn, Handflaeche zeigt zur Koerpermitte).
#     Dadurch haengt der Arm nicht durch; eine Schwerkraftkompensation entfaellt.
#   - Das Handgelenk steht fest.
#   - Schwerkraft ist an, Kontakte sind an.
#   - Kontakte gibt es nur zwischen den Fingerteilen der gewaehlten Hand,
#     dem Objekt, dem Tisch und dem Boden.
#   - RO-01: Zylinder Durchmesser 7 cm, Hoehe 25 cm, steht aufrecht auf dem Tisch.
#   - Der Tisch ist so hoch, dass die Mitte des Objekts auf Hoehe des Handgelenks liegt.
#   - Objektmitte im Handgelenk-System: x 0,118, y -0,054, z 0 m (in MuJoCo ermittelt,
#     17.12.2026). Abstand zur offenen Hand 4,7 mm. Die fruehere Schaetzung
#     (0,13 / -0,046) lag im Palm und in den offenen Fingern.
#   - Zustand wird mit 200 Hz gesendet, die Simulation laeuft in Echtzeit (absolute Uhr).
#   - --momentgrenze begrenzt alle 7 Fingermotoren beider Haende (actuatorfrcrange).
#     Ohne Angabe gelten die Modellwerte (thumb_0 +-2,45 Nm, uebrige +-1,4 Nm).
#   - Heben: Der Roboter haengt an einem freien Gelenk (floating_base_joint). Der Hub wird
#     ueber dessen Hoehe erzeugt; qvel z wird passend zum Verlauf gesetzt, damit der Kontakt
#     die richtige Relativgeschwindigkeit sieht. Arm und Hand bleiben in ihrer Pose.
#   - Festgehaltene Freiheitsgrade erhalten eine grosse Zusatztraegheit (--fest_traegheit),
#     der Loeser nutzt noslip (--noslip). Begruendung im Code bei szene_bauen().
#   - Der Ablauf (Phasen, Sollwinkel, Hub) steht in ablauf() und wird vom Testprogramm
#     mitbenutzt. Szene und Testprogramm brauchen dieselben Ablauf-Argumente.
#     Die Szene startet ihren Hubverlauf mit dem ersten empfangenen Befehl.
#
# Aufruf:
#   source ~/venv_sim/bin/activate
#   unset CYCLONEDDS_URI
#   python g1_dex3_szene.py
#   python g1_dex3_szene.py --masse 1.5 --reibung 0.4
#   python g1_dex3_szene.py --masse 1.5 --hub 0.20 --momentgrenze 0.49
#   python g1_dex3_szene.py --masse 1.5 --reibung 0.3 --hub 0.20 --momentgrenze 0.49 --zeitlupe 0.25
#
# Tasten im Fenster (eigene Belegung, die Szene rechnet selbst):
#   Leertaste  Pause ein/aus (Kamera bleibt beweglich)
#   Enter      Szene auf Anfang setzen; der Ablauf startet mit dem naechsten Lauf des Testprogramms
# Wiederholen: Testprogramm erneut starten. Kommen nach mind. 0,5 s Pause wieder Befehle,
# setzt die Szene sich selbst auf Anfang und startet den Ablauf neu.

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import mujoco
import mujoco.viewer

from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from g1_dex3_bruecke import (
    MODELL,
    FINGER,
    N,
    ZUSTAND_TAKT,
    Hand,
    festhalten_vorbereiten,
)

RADIUS = 0.035      # m, RO-01
HALBHOEHE = 0.125   # m, RO-01 (Hoehe 25 cm)
TISCH_HALB = (0.30, 0.45, 0.02)  # halbe Laenge, Breite, Dicke in m

# Sollwinkel der linken Hand in rad, Reihenfolge Motor 0 bis 6 wie FINGER
OFFEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
ZU = [0.0, 0.5, 1.2, -1.2, -1.3, -1.2, -1.3]
DAUMEN = (0, 1, 2)          # thumb_0, thumb_1, thumb_2; Rest: middle und index


def xml_erweitern(text, modell_pfad, masse, mu, tisch_pos, obj_mitte):
    """Fuegt Tisch und Objekt mit ihrer Position in den XML-Text ein.
    Die Position muss hier schon stimmen: Teile am Weltkoerper (Tisch) legt MuJoCo
    beim Laden fest. Ein spaeteres Aendern von model.geom_pos wirkt bei ihnen nicht."""
    meshdir = os.path.join(os.path.dirname(os.path.abspath(modell_pfad)), "meshes")
    if 'meshdir="meshes"' not in text:
        raise RuntimeError('Im Modell fehlt meshdir="meshes".')
    text = text.replace('meshdir="meshes"', f'meshdir="{meshdir}"')
    zusatz = (
        f'    <geom name="tisch" type="box" size="{TISCH_HALB[0]} {TISCH_HALB[1]} {TISCH_HALB[2]}"'
        f' pos="{tisch_pos[0]:.6f} {tisch_pos[1]:.6f} {tisch_pos[2]:.6f}"'
        f' rgba="0.55 0.42 0.28 1" friction="{mu} 0.005 0.0001"'
        f' contype="1" conaffinity="3"/>\n'
        f'    <body name="objekt" pos="{obj_mitte[0]:.6f} {obj_mitte[1]:.6f} {obj_mitte[2]:.6f}">\n'
        f'      <joint name="objekt_joint" type="free"/>\n'
        f'      <geom name="objekt_geom" type="cylinder" size="{RADIUS} {HALBHOEHE}"'
        f' mass="{masse}" rgba="0.2 0.6 0.9 1" friction="{mu} 0.005 0.0001" condim="4"'
        f' contype="1" conaffinity="3"/>\n'
        f'    </body>\n'
    )
    i = text.rfind("</worldbody>")
    if i < 0:
        raise RuntimeError("Im Modell fehlt </worldbody>.")
    return text[:i] + zusatz + text[i:]


def kollisionen_einrichten(model, seite, mu):
    """Fingerteile der gewaehlten Hand: Gruppe 2. Alle anderen Teile des Roboters: keine Kollision.
    Tisch, Objekt und Boden: Gruppe 1 und Antwort auf Gruppe 1 und 2.
    Hand-Hand (Finger gegen Finger, Finger gegen Handflaeche) wird nicht berechnet."""
    praefix = f"{seite}_hand_"
    hand_geoms = []
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gname in ("floor", "tisch", "objekt_geom"):
            continue
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        mesh = ""
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) or ""
        if bname.startswith(praefix) or mesh.startswith(praefix):
            model.geom_contype[g] = 2
            model.geom_conaffinity[g] = 0
            model.geom_friction[g, 0] = mu
            hand_geoms.append(g)
        else:
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
    return set(hand_geoms)


def argumente(liste=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", default=MODELL)
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--schnittstelle", default="lo")
    ap.add_argument("--masse", type=float, default=0.5, help="Masse des Objekts in kg")
    ap.add_argument("--reibung", type=float, default=0.6,
                    help="Reibwert Gleitreibung fuer Objekt, Tisch und Fingerteile")
    ap.add_argument("--objekt_x", type=float, default=0.118,
                    help="Objektmitte in Richtung der Finger, im Handgelenk-Koordinatensystem in m")
    ap.add_argument("--objekt_y", type=float, default=-0.054,
                    help="Objektmitte in Richtung Daumenseite, im Handgelenk-Koordinatensystem in m")
    ap.add_argument("--objekt_z", type=float, default=0.0,
                    help="Objektmitte in Richtung Handgelenk-z (oben), in m")
    ap.add_argument("--traegheit", type=float, default=0.002)
    ap.add_argument("--daempfung", type=float, default=0.005)
    ap.add_argument("--kamera", choices=["an", "aus"], default="an",
                    help="an: Blick von der linken Seite auf Hand, Objekt und Tisch")
    ap.add_argument("--zeitlupe", type=float, default=1.0,
                    help="Faktor Simulationszeit zu Wanduhr im Fenster, z. B. 0.25 = viermal langsamer")
    ap.add_argument("--fest_traegheit", type=float, default=1e6,
                    help="Zusatztraegheit (armature) der festgehaltenen Freiheitsgrade; 0 = wie Stufe 2")
    ap.add_argument("--noslip", type=int, default=10,
                    help="noslip_iterations des MuJoCo-Loesers gegen Kriechen im Kontakt; 0 = aus")
    ap.add_argument("--momentgrenze", type=float, default=None,
                    help="Grenze in Nm fuer alle 7 Fingermotoren; ohne Angabe Modellwerte")
    ablauf_argumente(ap)
    return ap.parse_args(liste)


# ---------------------------------------------------------------------------
# Ablauf UC-01 (gemeinsam fuer Szene und Testprogramm)
# ---------------------------------------------------------------------------

def ablauf_argumente(ap):
    ap.add_argument("--folge", choices=["gestuft", "gleichzeitig", "daumen_zuerst"], default="gestuft",
                    help="Schliessfolge. gestuft: erst index und middle, nach --pause der Daumen;"
                         " daumen_zuerst: erst der Daumen, nach --pause index und middle")
    ap.add_argument("--pause", type=float, default=1.0,
                    help="Pause zwischen den Gruppen beim gestuften Schliessen, in s")
    ap.add_argument("--schliesszeit", type=float, default=2.0,
                    help="Dauer einer Schliessbewegung in s (gleichzeitig: doppelte Dauer)")
    ap.add_argument("--oeffnen", default="gleichzeitig",
                    choices=["gleichzeitig", "daumen_zuerst", "finger_zuerst", "daumen_kraftlos",
                             "finger_dann_daumen_kraftlos"],
                    help="Oeffnungsfolge. daumen_kraftlos: Finger oeffnen, Daumen ab Oeffnungsbeginn"
                         " ohne Moment (kp = kd = tau = 0, ohne timeout-Bit) bis zum Ende;"
                         " finger_dann_daumen_kraftlos: erst Finger oeffnen, nach --oeffnen_pause"
                         " Daumen ohne Moment")
    ap.add_argument("--oeffnen_pause", type=float, default=1.0,
                    help="Pause zwischen den Gruppen beim gestuften Oeffnen, in s")
    ap.add_argument("--hub", type=float, default=0.0,
                    help="Hubhoehe der Hand in m; 0 = nicht heben (Halten am Tisch)")
    ap.add_argument("--hubzeit", type=float, default=2.0, help="Dauer Heben und Absenken in s")
    ap.add_argument("--haltezeit", type=float, default=5.0, help="Haltezeit (oben oder am Tisch) in s")
    ap.add_argument("--wegheben", type=float, default=0.0,
                    help="Nach Oeffnen und Ruhe die Hand um diese Hoehe in m anheben (TF-003-05)")


def _ph(name, dauer, sf, sd, hub=(0.0, 0.0), kraftlos=False):
    """Phase: sf, sd = (Anfang, Ende) fuer Finger und Daumen (0 offen .. 1 zu), linear;
    hub = (Anfang, Ende) in m, glatter Verlauf; kraftlos: Daumen ohne Moment."""
    return SimpleNamespace(name=name, dauer=dauer, sf=sf, sd=sd, hub=hub, kraftlos=kraftlos)


def phasen(p):
    """Liste der Phasen des Ablaufs UC-01."""
    T, P = p.schliesszeit, p.pause
    liste = [_ph("Offen", 2.0, (0, 0), (0, 0))]
    if p.folge == "gleichzeitig":
        liste.append(_ph("Schliessen", 2.0 * T, (0, 1), (0, 1)))
    elif p.folge == "gestuft":
        liste += [_ph("Finger", T, (0, 1), (0, 0)), _ph("Pause", P, (1, 1), (0, 0)),
                  _ph("Daumen", T, (1, 1), (0, 1))]
    else:   # daumen_zuerst
        liste += [_ph("Daumen", T, (0, 0), (0, 1)), _ph("Pause", P, (0, 0), (1, 1)),
                  _ph("Finger", T, (0, 1), (1, 1))]
    liste.append(_ph("Anziehen", 1.0, (1, 1), (1, 1)))
    H = p.hub
    if H > 0.0:
        liste += [_ph("Heben", p.hubzeit, (1, 1), (1, 1), (0, H)),
                  _ph("Oben", p.haltezeit, (1, 1), (1, 1), (H, H)),
                  _ph("Senken", p.hubzeit, (1, 1), (1, 1), (H, 0)),
                  _ph("Absetzen", 1.0, (1, 1), (1, 1))]
    else:
        liste.append(_ph("Halten", p.haltezeit, (1, 1), (1, 1)))
    # Oeffnen: gleichzeitig 3 s; gestuft je Gruppe 1,5 s mit --oeffnen_pause dazwischen
    O, OP = p.oeffnen, p.oeffnen_pause
    if O == "gleichzeitig":
        liste.append(_ph("Oeffnen", 3.0, (1, 0), (1, 0)))
        kl = False
    elif O == "daumen_zuerst":
        liste += [_ph("OeffnenDaumen", 1.5, (1, 1), (1, 0)), _ph("OeffnenPause", OP, (1, 1), (0, 0)),
                  _ph("OeffnenFinger", 1.5, (1, 0), (0, 0))]
        kl = False
    elif O == "finger_zuerst":
        liste += [_ph("OeffnenFinger", 1.5, (1, 0), (1, 1)), _ph("OeffnenPause", OP, (0, 0), (1, 1)),
                  _ph("OeffnenDaumen", 1.5, (0, 0), (1, 0))]
        kl = False
    elif O == "daumen_kraftlos":
        liste.append(_ph("OeffnenFinger", 3.0, (1, 0), (1, 1), kraftlos=True))
        kl = True
    else:   # finger_dann_daumen_kraftlos
        liste += [_ph("OeffnenFinger", 1.5, (1, 0), (1, 1)), _ph("OeffnenPause", OP, (0, 0), (1, 1)),
                  _ph("DaumenKraftlos", 1.5, (0, 0), (1, 1), kraftlos=True)]
        kl = True
    # Nach dem Oeffnen: Daumen bleibt bei den kraftlos-Varianten ohne Moment
    sd_ruhe = (1, 1) if kl else (0, 0)
    liste.append(_ph("Ruhe", 2.0, (0, 0), sd_ruhe, kraftlos=kl))
    W = getattr(p, "wegheben", 0.0)
    if W > 0.0:
        liste += [_ph("Weg", p.hubzeit, (0, 0), sd_ruhe, (0, W), kraftlos=kl),
                  _ph("Nachher", 2.0, (0, 0), sd_ruhe, (W, W), kraftlos=kl)]
    return liste


OEFFNUNGSPHASEN = ("Oeffnen", "OeffnenDaumen", "OeffnenFinger", "OeffnenPause", "DaumenKraftlos")


def glatt(x):
    """Verlauf ohne Ruck (Polynom 5. Grades): Weg, Geschwindigkeit und Beschleunigung
    beginnen und enden bei 0. Gibt Weg 0..1 und Ableitung nach x zurueck."""
    x = min(max(x, 0.0), 1.0)
    return 10 * x**3 - 15 * x**4 + 6 * x**5, 30 * x**2 - 60 * x**3 + 30 * x**4


def ablauf(t, p):
    """Sollwerte zur Zeit t (s seit Ablaufbeginn).
    Rueckgabe: phase, s_finger, s_daumen (0 offen .. 1 zu), hub (m), v_hub (m/s),
    daumen_kraftlos, ende."""
    rest = t
    for ph in phasen(p):
        if rest < ph.dauer:
            break
        rest -= ph.dauer
    else:
        return SimpleNamespace(phase="Ende", s_finger=0.0, s_daumen=0.0, hub=0.0, v_hub=0.0,
                               daumen_kraftlos=False, ende=True)
    x = rest / ph.dauer
    sf = ph.sf[0] + x * (ph.sf[1] - ph.sf[0])
    sd = ph.sd[0] + x * (ph.sd[1] - ph.sd[0])
    w, dw = glatt(x)
    h0, h1 = ph.hub
    hub = h0 + w * (h1 - h0)
    v = (h1 - h0) * dw / ph.dauer
    return SimpleNamespace(phase=ph.name, s_finger=sf, s_daumen=sd, hub=hub, v_hub=v,
                           daumen_kraftlos=ph.kraftlos, ende=False)


def q_soll(a):
    """Sollwinkel der 7 Motoren aus dem Ablaufpunkt a."""
    return [OFFEN[i] + (a.s_daumen if i in DAUMEN else a.s_finger) * (ZU[i] - OFFEN[i])
            for i in range(N)]


def momentgrenze_setzen(model, grenze):
    """Begrenzt alle 7 Fingermotoren beider Haende auf +-grenze (actuatorfrcrange).
    Muss vor dem Anlegen der Klasse Hand geschehen, die die Grenzen aus dem Modell liest."""
    for s in ("left", "right"):
        for f in FINGER:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_hand_{f}_joint")
            model.jnt_actfrclimited[jid] = 1
            model.jnt_actfrcrange[jid] = [-grenze, grenze]


def festhalten(data, sz, hub=0.0, v_hub=0.0):
    """Alles ausser Fingern und Objekt auf die Anfangswerte setzen, Rumpf um hub angehoben.
    qvel z des freien Gelenks folgt dem Hubverlauf (fuer die Reibung im naechsten Schritt)."""
    data.qpos[sz.qpos_idx] = sz.q0
    data.qvel[sz.dof_idx] = 0.0
    data.qpos[sz.basis_qz] += hub
    data.qvel[sz.basis_vz] = v_hub


def szene_bauen(args):
    """Baut Modell und Daten der Szene. Ohne DDS und ohne Fenster,
    damit dieselbe Szene auch fuer Pruefungen ohne Bildschirm nutzbar ist."""
    seite = "left"

    # 1. Lage des Handgelenks aus dem unveraenderten Modell (Ausgangspose, alle Winkel 0)
    basis = mujoco.MjModel.from_xml_path(args.modell)
    basis_data = mujoco.MjData(basis)
    mujoco.mj_forward(basis, basis_data)
    wid = mujoco.mj_name2id(basis, mujoco.mjtObj.mjOBJ_BODY, f"{seite}_wrist_yaw_link")
    if wid < 0:
        raise RuntimeError("Körper left_wrist_yaw_link fehlt im Modell.")
    hand_pos = basis_data.xpos[wid].copy()
    hand_r = basis_data.xmat[wid].reshape(3, 3).copy()
    versatz = np.array([args.objekt_x, args.objekt_y, args.objekt_z])
    obj_mitte = hand_pos + hand_r @ versatz
    tisch_oben = obj_mitte[2] - HALBHOEHE
    tisch_pos = [obj_mitte[0] + 0.20, 0.0, tisch_oben - TISCH_HALB[2]]
    del basis, basis_data

    # 2. Modell mit Tisch und Objekt an dieser Stelle laden
    with open(args.modell, "r", encoding="utf-8") as f:
        xml_text = f.read()
    xml_text = xml_erweitern(xml_text, args.modell, args.masse, args.reibung, tisch_pos, obj_mitte)
    model = mujoco.MjModel.from_xml_string(xml_text)
    data = mujoco.MjData(model)

    # Reibkegel nach MuJoCo-Empfehlung fuer Greifen
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10.0

    hand_geoms = kollisionen_einrichten(model, seite, args.reibung)

    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tisch")
    oj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "objekt_joint")
    oadr = int(model.jnt_qposadr[oj])
    og = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "objekt_geom")
    mujoco.mj_forward(model, data)

    # Traegheit und Daempfung der Fingergelenke beider Haende (wie in der Bruecke)
    for s in ("left", "right"):
        for f in FINGER:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_hand_{f}_joint")
            model.dof_armature[model.jnt_dofadr[jid]] = args.traegheit
            model.dof_damping[model.jnt_dofadr[jid]] = args.daempfung

    # alles ausser den Fingern und dem Objekt wird festgehalten
    frei = set(["objekt_joint"])
    for s in ("left", "right"):
        for f in FINGER:
            frei.add(f"{s}_hand_{f}_joint")
    qpos_idx, dof_idx, q0 = festhalten_vorbereiten(model, data, frei)

    # Festgehaltene Freiheitsgrade: Sie werden nach jedem Schritt zurueckgesetzt, sind aber
    # innerhalb des Schritts frei. Ohne Zusatztraegheit faellt der Rumpf (ca. 35 kg) im Schritt
    # unter der Schwerkraft, und Gegenkraefte der Finger drehen das Handgelenk. Gemessen
    # 17.12.2026: Beim Heben rutschte die Hand am Objekt hoch, das Objekt blieb am Tisch;
    # in Stufe 2 drueckte die Hand das Objekt mit ca. 8 N zusaetzlich auf den Tisch.
    # Eine sehr grosse Zusatztraegheit haelt sie auch im Schritt auf dem Sollverlauf.
    model.dof_armature[dof_idx] += args.fest_traegheit

    # Weiche Kontakte lassen unter Dauerlast ein langsames Kriechen zu (gemessen: 10 mm in 5 s
    # bei 1,5 kg trotz 0,6 x 78 N Reibkraft). Der noslip-Loeser von MuJoCo unterdrueckt das.
    model.opt.noslip_iterations = args.noslip

    if args.momentgrenze is not None:
        momentgrenze_setzen(model, args.momentgrenze)

    # Hub ueber das freie Gelenk des Rumpfs
    bj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if bj < 0 or model.jnt_type[bj] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError("Kein freies Gelenk floating_base_joint: Heben so nicht moeglich.")
    basis_qz = int(model.jnt_qposadr[bj]) + 2
    basis_vz = int(model.jnt_dofadr[bj]) + 2
    wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{seite}_wrist_yaw_link")

    return SimpleNamespace(
        basis_qz=basis_qz, basis_vz=basis_vz, wid=wid,
        model=model, data=data, seite=seite, hand_geoms=hand_geoms,
        hand_pos=hand_pos, obj_mitte=obj_mitte, tisch_oben=tisch_oben,
        tid=tid, og=og, oadr=oadr, qpos_idx=qpos_idx, dof_idx=dof_idx, q0=q0,
    )


_f6 = np.zeros(6)
_R = np.zeros(9)


def messen(sz):
    """Messwerte des Objekts: Lage, Kippung, Kontakte und Normalkraefte zu Hand und Tisch.
    rel_z: Hoehe der Objektmitte ueber dem Handgelenk in m (Absinken = Abnahme von rel_z)."""
    model, data = sz.model, sz.data
    pos = data.qpos[sz.oadr:sz.oadr + 3].copy()
    mujoco.mju_quat2Mat(_R, data.qpos[sz.oadr + 3:sz.oadr + 7])
    kipp = float(np.degrees(np.arccos(min(1.0, _R[8]))))
    n_hand = 0
    n_tisch = 0
    kraft_hand = 0.0
    kraft_tisch = 0.0
    for k in range(data.ncon):
        c = data.contact[k]
        if c.geom1 == sz.og:
            andere = c.geom2
        elif c.geom2 == sz.og:
            andere = c.geom1
        else:
            continue
        mujoco.mj_contactForce(model, data, k, _f6)
        if andere in sz.hand_geoms:
            n_hand += 1
            kraft_hand += _f6[0]
        elif andere == sz.tid:
            n_tisch += 1
            kraft_tisch += _f6[0]
    rel_z = float(pos[2] - data.xpos[sz.wid][2])
    return SimpleNamespace(pos=pos, kipp=kipp, n_hand=n_hand, n_tisch=n_tisch,
                           kraft_hand=kraft_hand, kraft_tisch=kraft_tisch, rel_z=rel_z)


def main():
    args = argumente()

    if args.schnittstelle != "lo":
        print("Abbruch: Die Szene läuft nur über die Schnittstelle 'lo'.")
        print("Damit erreicht sie nie den echten Roboter.")
        sys.exit(1)
    if os.environ.get("CYCLONEDDS_URI"):
        print("Hinweis: CYCLONEDDS_URI ist gesetzt. Besser vorher: unset CYCLONEDDS_URI")

    sz = szene_bauen(args)
    model, data, seite, hand_geoms = sz.model, sz.data, sz.seite, sz.hand_geoms
    hand_pos, obj_mitte, tisch_oben = sz.hand_pos, sz.obj_mitte, sz.tisch_oben

    ChannelFactoryInitialize(args.domain, args.schnittstelle)
    haende = [Hand(model, "left"), Hand(model, "right")]

    print("Szene bereit.")
    print(f"  Modell:           {args.modell}")
    print(f"  Hand (Kollision): {seite}, {len(hand_geoms)} Kollisionsteile (erwartet: 8)")
    print(f"  Handgelenk:       x {hand_pos[0]:.3f}  y {hand_pos[1]:.3f}  z {hand_pos[2]:.3f} m")
    print(f"  Objekt RO-01:     Durchmesser {2*RADIUS*100:.0f} cm, Höhe {2*HALBHOEHE*100:.0f} cm,"
          f" Masse {args.masse} kg")
    print(f"  Objektmitte:      x {obj_mitte[0]:.3f}  y {obj_mitte[1]:.3f}  z {obj_mitte[2]:.3f} m")
    print(f"  Tischoberseite:   z {tisch_oben:.3f} m")
    print(f"  Reibwert:         {args.reibung}")
    print(f"  Festhalten:       Zusatzträgheit {args.fest_traegheit:g}, noslip {args.noslip}")
    grenzen = sorted(set(f"{h:.3f}" for h in haende[0].m_max))
    print(f"  Momentgrenze:     {'Modellwerte' if args.momentgrenze is None else args.momentgrenze} Nm"
          f"  (wirksam links: {', '.join(grenzen)} Nm)")
    print(f"  Ablauf:           Folge {args.folge}, Pause {args.pause} s, Hub {args.hub} m,"
          f" Hubzeit {args.hubzeit} s, Haltezeit {args.haltezeit} s")
    print(f"                    Oeffnen {args.oeffnen}, Pause {args.oeffnen_pause} s,"
          f" Wegheben {args.wegheben} m")
    print("                    Start mit dem ersten Befehl. Testprogramm mit denselben Ablauf-Argumenten starten.")
    print(f"  Befehle:          {haende[0].topic_cmd}")
    print(f"  Zustand:          {haende[0].topic_state}")

    naechster_zustand = 0.0
    naechste_meldung = 1.0
    schritt_nr = 0
    start = obj_mitte.copy()
    gesendet = 0
    wand_alt = time.perf_counter()
    sim_alt = data.time
    t_ablauf_null = None
    rel_null = None
    if args.zeitlupe <= 0:
        print("Abbruch: --zeitlupe muss größer als 0 sein.")
        sys.exit(1)
    print("  Zeitlupe:         " + (f"{args.zeitlupe:g} (Simulation läuft {1/args.zeitlupe:g}-mal langsamer)"
                                    if args.zeitlupe != 1.0 else "aus"))
    print("  Tasten:           Leertaste = Pause ein/aus, Enter = Szene auf Anfang")
    print("  Wiederholen:      Testprogramm erneut starten (Szene setzt sich dann selbst zurück)")

    tasten = {"pause": False, "zurueck": False}

    def taste(code):
        # GLFW-Tastencodes: 32 Leertaste, 257 Enter
        if code == 32:
            tasten["pause"] = not tasten["pause"]
            print("  >> Pause" if tasten["pause"] else "  >> weiter")
        elif code == 257:
            tasten["zurueck"] = True

    LUECKE = 0.5            # s Wanduhr ohne Befehle: danach gilt ein Befehl als neuer Lauf
    befehle_alt = haende[0].anzahl_befehle
    letzter_befehl = None   # Wanduhr des letzten neuen Befehls

    def zuruecksetzen():
        mujoco.mj_resetData(model, data)
        festhalten(data, sz)
        mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, key_callback=taste) as viewer:
        if args.kamera == "an":
            # Blick von der linken Seite des Roboters (Kamera bei +y, schaut nach -y):
            # linke Hand, Objekt und Tisch frei, der rechte Arm verdeckt nichts.
            viewer.cam.lookat[:] = [obj_mitte[0], obj_mitte[1], obj_mitte[2] - 0.03]
            viewer.cam.distance = 0.9
            viewer.cam.azimuth = -90
            viewer.cam.elevation = -10

        # Takt gegen die absolute Uhr: Simulationszeit folgt der Wanduhr (mal Zeitlupe).
        # Ein relatives Schlafen je Schritt summiert Ueberschlafen und viewer.sync auf
        # (gemessen: Echtzeitfaktor 0,76 und damit nur ca. 126 Zustaende/s).
        wand_null = time.perf_counter()
        sim_null = data.time

        while viewer.is_running():
            jetzt = time.perf_counter()

            # Neuer Lauf des Testprogramms? (Befehle nach einer Luecke)
            n = haende[0].anzahl_befehle
            if n != befehle_alt:
                neuer_lauf = letzter_befehl is None or (jetzt - letzter_befehl) >= LUECKE
                befehle_alt = n
                letzter_befehl = jetzt
                if neuer_lauf:
                    if t_ablauf_null is not None:
                        zuruecksetzen()
                        print("  >> neuer Lauf: Szene auf Anfang gesetzt")
                    t_ablauf_null = data.time
                    rel_null = None
                    naechster_zustand = data.time
                    naechste_meldung = data.time + 1.0
                    sim_alt, wand_alt, gesendet = data.time, jetzt, 0
                    wand_null, sim_null = jetzt, data.time

            if tasten["zurueck"]:
                tasten["zurueck"] = False
                zuruecksetzen()
                t_ablauf_null = None
                rel_null = None
                naechster_zustand = data.time
                naechste_meldung = data.time + 1.0
                sim_alt, wand_alt, gesendet = data.time, jetzt, 0
                wand_null, sim_null = jetzt, data.time
                print("  >> Szene auf Anfang gesetzt; wartet auf den nächsten Lauf des Testprogramms")

            if tasten["pause"]:
                viewer.sync()
                time.sleep(0.02)
                wand_null, sim_null = time.perf_counter(), data.time
                wand_alt, sim_alt, gesendet = time.perf_counter(), data.time, 0
                continue

            for h in haende:
                h.steuern(data)

            mujoco.mj_step(model, data)

            if t_ablauf_null is not None:
                a_pkt = ablauf(data.time - t_ablauf_null, args)
                festhalten(data, sz, a_pkt.hub, a_pkt.v_hub)
                phase = a_pkt.phase
            else:
                festhalten(data, sz)
                phase = "warten"

            # Zustand im Mittel alle ZUSTAND_TAKT (200 Hz Simulationszeit). Der Takt wird
            # fortgeschrieben, nicht neu angesetzt: sonst 6-ms-Takt (167 Hz).
            # Das Testprogramm nutzt die Zahl der Zustaende als Uhr (5 ms je Zustand).
            if data.time >= naechster_zustand - 1e-9:
                for h in haende:
                    h.senden(data)
                gesendet += 1
                naechster_zustand += ZUSTAND_TAKT
                if naechster_zustand <= data.time:
                    naechster_zustand = data.time + ZUSTAND_TAKT

            schritt_nr += 1
            if schritt_nr % 10 == 0:
                viewer.sync()

            if data.time >= naechste_meldung:
                m = messen(sz)
                if rel_null is None:
                    rel_null = m.rel_z
                d = (m.pos - start) * 1000.0
                absinken = (rel_null - m.rel_z) * 1000.0
                a = haende[0].anzahl_befehle
                wand = time.perf_counter()
                echtzeit = (data.time - sim_alt) / max(wand - wand_alt, 1e-6)
                rate = gesendet / max(wand - wand_alt, 1e-6)
                gesendet = 0
                wand_alt = wand
                sim_alt = data.time
                print(
                    f"t = {data.time:5.1f} s {phase:10s} Objekt: dx {d[0]:6.1f}  dy {d[1]:6.1f}  dz {d[2]:6.1f} mm"
                    f"  Absinken zur Hand {absinken:5.1f} mm  Kippung {m.kipp:4.1f} Grad"
                    f"   Kontakte Hand: {m.n_hand}, Normalkraft {m.kraft_hand:5.1f} N"
                    f"   Tisch: {m.kraft_tisch:5.1f} N   Befehle links: {a}"
                    f"   Echtzeit {echtzeit:4.2f}, Zustand {rate:5.1f}/s"
                )
                naechste_meldung += 1.0

            rest = wand_null + (data.time - sim_null) / args.zeitlupe - time.perf_counter()
            if rest > 0:
                time.sleep(rest)
            elif rest < -0.1:
                # Rueckstand ueber 0,1 s (z. B. Fenster verschoben): nicht aufholen, neu ansetzen
                wand_null = time.perf_counter()
                sim_null = data.time

if __name__ == "__main__":
    main()
