#!/usr/bin/env python3
# g1_dex3_bruecke.py
#
# Bruecke zwischen DDS und MuJoCo fuer die Dex3-Haende des G1.
#
#   Dein Programm  --HandCmd_-->  Bruecke  --Moment-->  MuJoCo
#   Dein Programm  <--HandState_--  Bruecke  <--q, dq, Moment--  MuJoCo
#
# Stufe 1: Koerper, Arme und Beine sind festgehalten, keine Schwerkraft,
# keine Kontakte. Nur die 14 Fingergelenke bewegen sich.
#
# Moment je Motor (wie die Hand es rechnet, wie Unitrees eigene Bruecke):
#   Moment = tau + kp * (q_soll - q_ist) + kd * (dq_soll - dq_ist)
# begrenzt auf den Bereich actuatorfrcrange aus dem Modell.
#
# Aufruf:
#   source ~/venv_sim/bin/activate
#   unset CYCLONEDDS_URI
#   python g1_dex3_bruecke.py

import argparse
import os
import sys
import threading
import time

import numpy as np
import mujoco
import mujoco.viewer

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandState_

MODELL = os.path.expanduser(
    "~/unitree_ros_models/robots/g1_description/g1_29dof_with_hand.xml"
)

# Reihenfolge der Motoren 0 bis 6 in HandCmd_ und HandState_
FINGER = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
N = len(FINGER)

# Ersatzwert, falls das Modell keinen Momentbereich hat
MOMENT_STANDARD = 1.4

# Sendetakt des Zustands in Sekunden (200 Hz)
ZUSTAND_TAKT = 0.005


class Hand:
    """Eine Hand: 7 Gelenke, Befehle von DDS, Zustand nach DDS."""

    def __init__(self, model, seite):
        self.seite = seite
        self.lock = threading.Lock()
        self.anzahl_befehle = 0

        # zuletzt empfangene Befehle (Soll)
        self.q_soll = np.zeros(N)
        self.dq_soll = np.zeros(N)
        self.tau = np.zeros(N)
        self.kp = np.zeros(N)
        self.kd = np.zeros(N)
        self.timeout = np.zeros(N, dtype=bool)

        # Zuordnung nach Namen, nicht nach Nummer
        self.gelenk_id = []
        self.qpos_adr = []
        self.dof_adr = []
        self.aktor_id = []
        self.m_min = np.zeros(N)
        self.m_max = np.zeros(N)
        for i, f in enumerate(FINGER):
            name = f"{seite}_hand_{f}_joint"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"Gelenk nicht im Modell: {name}")
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise RuntimeError(f"Motor nicht im Modell: {name}")
            self.gelenk_id.append(jid)
            self.qpos_adr.append(int(model.jnt_qposadr[jid]))
            self.dof_adr.append(int(model.jnt_dofadr[jid]))
            self.aktor_id.append(aid)
            lo, hi = model.jnt_actfrcrange[jid]
            if lo == 0.0 and hi == 0.0:
                lo, hi = -MOMENT_STANDARD, MOMENT_STANDARD
            self.m_min[i] = lo
            self.m_max[i] = hi

        # Zustandsnachricht einmal anlegen
        self.zustand = unitree_hg_msg_dds__HandState_()

        # Topics wie in g1_dex3_example.cpp
        self.topic_cmd = f"rt/dex3/{seite}/cmd"
        self.topic_state = f"rt/lf/dex3/{seite}/state"
        self.topic_state_alt = f"rt/dex3/{seite}/state"

        self.sub = ChannelSubscriber(self.topic_cmd, HandCmd_)
        self.sub.Init(self.befehl_empfangen, 0)
        self.pub = ChannelPublisher(self.topic_state, HandState_)
        self.pub.Init()
        self.pub_alt = ChannelPublisher(self.topic_state_alt, HandState_)
        self.pub_alt.Init()

    # --- DDS: Befehl kommt an (laeuft im DDS-Thread, bewusst kurz) ---
    def befehl_empfangen(self, msg):
        n = min(N, len(msg.motor_cmd))
        with self.lock:
            for i in range(n):
                c = msg.motor_cmd[i]
                self.q_soll[i] = c.q
                self.dq_soll[i] = c.dq
                self.tau[i] = c.tau
                self.kp[i] = c.kp
                self.kd[i] = c.kd
                # Bit 7 von mode ist timeout: dann kein Moment
                self.timeout[i] = bool((c.mode >> 7) & 1)
            self.anzahl_befehle += 1

    # --- Simulationsschritt: Moment berechnen und an MuJoCo geben ---
    def steuern(self, data):
        with self.lock:
            q_soll = self.q_soll.copy()
            dq_soll = self.dq_soll.copy()
            tau = self.tau.copy()
            kp = self.kp.copy()
            kd = self.kd.copy()
            timeout = self.timeout.copy()
        for i in range(N):
            if timeout[i]:
                moment = 0.0
            else:
                q_ist = data.qpos[self.qpos_adr[i]]
                dq_ist = data.qvel[self.dof_adr[i]]
                moment = tau[i] + kp[i] * (q_soll[i] - q_ist) + kd[i] * (dq_soll[i] - dq_ist)
            moment = min(max(moment, self.m_min[i]), self.m_max[i])
            data.ctrl[self.aktor_id[i]] = moment

    # --- Zustand aus MuJoCo lesen und senden ---
    def senden(self, data):
        z = self.zustand
        for i in range(N):
            ms = z.motor_state[i]
            ms.q = float(data.qpos[self.qpos_adr[i]])
            ms.dq = float(data.qvel[self.dof_adr[i]])
            ms.tau_est = float(data.actuator_force[self.aktor_id[i]])
        self.pub.Write(z)
        self.pub_alt.Write(z)


def festhalten_vorbereiten(model, data, hand_gelenke):
    """Alle Gelenke ausser den Fingern werden jeden Schritt auf den Anfangswert gesetzt."""
    qpos_idx = []
    dof_idx = []
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name in hand_gelenke:
            continue
        typ = model.jnt_type[j]
        qa = int(model.jnt_qposadr[j])
        da = int(model.jnt_dofadr[j])
        if typ == mujoco.mjtJoint.mjJNT_FREE:
            qpos_idx += list(range(qa, qa + 7))
            dof_idx += list(range(da, da + 6))
        elif typ == mujoco.mjtJoint.mjJNT_BALL:
            qpos_idx += list(range(qa, qa + 4))
            dof_idx += list(range(da, da + 3))
        else:
            qpos_idx.append(qa)
            dof_idx.append(da)
    qpos_idx = np.array(qpos_idx, dtype=int)
    dof_idx = np.array(dof_idx, dtype=int)
    q0 = data.qpos[qpos_idx].copy()
    return qpos_idx, dof_idx, q0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", default=MODELL)
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--schnittstelle", default="lo")
    ap.add_argument(
        "--andere_schnittstelle_erlauben",
        action="store_true",
        help="nur wenn Du sicher bist, dass kein echter Roboter erreichbar ist",
    )
    ap.add_argument("--kamera", choices=["links", "rechts", "aus"], default="links")
    ap.add_argument("--traegheit", type=float, default=0.002,
                    help="zusaetzliche Traegheit (armature) der Fingergelenke in kg m^2")
    ap.add_argument("--daempfung", type=float, default=0.005,
                    help="Reibung der Fingergelenke in Nm s/rad")
    args = ap.parse_args()

    # Schutz: Die Simulation darf nie ueber die Schnittstelle zum echten Roboter laufen
    if args.schnittstelle != "lo" and not args.andere_schnittstelle_erlauben:
        print("Abbruch: Die Brücke läuft nur über die Schnittstelle 'lo'.")
        print("Damit erreicht sie nie den echten Roboter.")
        sys.exit(1)

    if os.environ.get("CYCLONEDDS_URI"):
        print("Hinweis: CYCLONEDDS_URI ist gesetzt. Besser vorher: unset CYCLONEDDS_URI")

    model = mujoco.MjModel.from_xml_path(args.modell)
    data = mujoco.MjData(model)

    # Stufe 1: keine Schwerkraft, keine Kontakte
    model.opt.gravity[:] = 0.0
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

    mujoco.mj_forward(model, data)

    ChannelFactoryInitialize(args.domain, args.schnittstelle)

    haende = [Hand(model, "left"), Hand(model, "right")]

    # Die Fingerglieder haben im Modell nur ca. 0,000005 bis 0,00002 kg m^2 Traegheit.
    # Mit kd = 0,1 und 2 ms Schritt schwingt die Rechnung dann auf. Ein echter Motor
    # hat durch Getriebe und Rotor mehr Traegheit und etwas Reibung. Beides setzen wir hier.
    for h in haende:
        for i in range(N):
            model.dof_armature[h.dof_adr[i]] = args.traegheit
            model.dof_damping[h.dof_adr[i]] = args.daempfung

    hand_gelenke = set()
    for h in haende:
        for f in FINGER:
            hand_gelenke.add(f"{h.seite}_hand_{f}_joint")
    qpos_idx, dof_idx, q0 = festhalten_vorbereiten(model, data, hand_gelenke)

    print("Brücke bereit.")
    print(f"  Modell:         {args.modell}")
    print(f"  Domain / IF:    {args.domain} / {args.schnittstelle}")
    for h in haende:
        print(f"  {h.seite:5s} Befehle:  {h.topic_cmd}")
        print(f"  {h.seite:5s} Zustand:  {h.topic_state}  und  {h.topic_state_alt}")
        for i, f in enumerate(FINGER):
            lo, hi = model.jnt_range[h.gelenk_id[i]]
            print(
                f"    Motor {i} {f:9s} Winkel {np.degrees(lo):7.1f} bis {np.degrees(hi):6.1f} Grad,"
                f" Moment +-{h.m_max[i]:.2f} Nm"
            )

    naechster_zustand = 0.0
    naechste_meldung = 2.0
    schritt_nr = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if args.kamera != "aus":
            seite = "left" if args.kamera == "links" else "right"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{seite}_hand_middle_0_link")
            if bid >= 0:
                viewer.cam.lookat[:] = data.xpos[bid]
                viewer.cam.distance = 0.5
                viewer.cam.azimuth = 150
                viewer.cam.elevation = -20

        # Takt gegen die absolute Uhr: Simulationszeit folgt der Wanduhr.
        # Relatives Schlafen je Schritt summierte Ueberschlafen und viewer.sync auf
        # (gemessen 17.12.2026: Echtzeitfaktor 0,76, nur ca. 126 Zustaende/s).
        wand_null = time.perf_counter()
        sim_null = data.time

        while viewer.is_running():
            for h in haende:
                h.steuern(data)

            mujoco.mj_step(model, data)

            # alles ausser den Fingern festhalten
            data.qpos[qpos_idx] = q0
            data.qvel[dof_idx] = 0.0

            # Zustand im Mittel alle ZUSTAND_TAKT (200 Hz). Der Takt wird fortgeschrieben,
            # nicht neu angesetzt: sonst ergibt sich bei 2-ms-Schritten ein 6-ms-Takt (167 Hz).
            if data.time >= naechster_zustand - 1e-9:
                for h in haende:
                    h.senden(data)
                naechster_zustand += ZUSTAND_TAKT
                if naechster_zustand <= data.time:
                    naechster_zustand = data.time + ZUSTAND_TAKT

            schritt_nr += 1
            if schritt_nr % 10 == 0:
                viewer.sync()

            if data.time >= naechste_meldung:
                a = haende[0].anzahl_befehle
                b = haende[1].anzahl_befehle
                print(f"t = {data.time:6.1f} s   Befehle empfangen: links {a}, rechts {b}")
                naechste_meldung = data.time + 2.0

            rest = wand_null + (data.time - sim_null) - time.perf_counter()
            if rest > 0:
                time.sleep(rest)
            elif rest < -0.1:
                # Rueckstand ueber 0,1 s (z. B. Fenster verschoben): nicht aufholen, neu ansetzen
                wand_null = time.perf_counter()
                sim_null = data.time


if __name__ == "__main__":
    main()
