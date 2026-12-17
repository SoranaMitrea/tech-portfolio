#!/usr/bin/env python3
# g1_dex3_test_szene.py
#
# Testprogramm fuer die Szene g1_dex3_szene.py (linke Hand), Stufe 2 und 3.
# Der Ablauf (UC-01) steht in g1_dex3_szene.ablauf() und gilt fuer beide Programme:
#   Offen 2 s - Schliessen - Anziehen 1 s - (Heben, Oben, Senken, Absetzen) oder Halten
#   - Oeffnen 3 s - Ruhe 2 s - Stop 1 s (timeout-Bit, kein Moment)
# Schliessen:
#   --folge gestuft (Standard): erst index und middle, nach --pause der Daumen
#   --folge gleichzeitig: alle 7 Gelenke zugleich (Ablauf aus Stufe 2)
#
# Betriebsarten:
#   1. Live (Standard): sendet HandCmd_ ueber DDS an die laufende Szene und liest HandState_.
#      Ablaufuhr = Simulationszeit der Szene, gezaehlt ueber die empfangenen Zustaende
#      (je Zustand 5 ms, ZUSTAND_TAKT). Damit bleibt das Testprogramm auch bei --zeitlupe
#      und Pause der Szene im Takt. Erneuter Start = Wiederholung (Szene setzt sich zurueck).
#      Szene und Testprogramm mit denselben Ablauf-Argumenten starten, z. B.:
#        python g1_dex3_szene.py --masse 1.5 --hub 0.2 --momentgrenze 0.49
#        python g1_dex3_test_szene.py --hub 0.2
#   2. --ohne_fenster: ein Lauf ohne Fenster und ohne DDS-Uebertragung. Die Befehle gehen
#      durch dieselbe Klasse Hand der Bruecke (befehl_empfangen -> steuern), nur ohne Netz.
#      Die Simulation laeuft so schnell wie moeglich.
#   3. --matrix: Testmatrix Stufe 2/3 ohne Fenster, Ergebnis als Tabelle und JSON.
#   4. --fenster: wie --ohne_fenster (kein Netzverkehr), aber mit MuJoCo-Fenster.
#      --kamera oben|seite|frei, --zeitlupe FAKTOR (0.25 = viermal langsamer als Echtzeit).
#      Kontaktpunkte und Kontaktkraefte als Pfeile, eingeblendete Werte. Leertaste = Pause.
#   5. --video DATEI.mp4: wie --ohne_fenster, dazu offscreen gerendertes Video (oben und
#      Seite nebeneinander, je 960 x 540, 30 Bilder/s, H.264 ueber ffmpeg).
#      --video_tempo FAKTOR (0.5 = halbe Geschwindigkeit).
#   Fenster und Video lesen nur (Beobachter nach jedem Schritt); die Physik ist dieselbe.
#   Nur die Darstellung aendert sich: Objekt halb durchsichtig, rechter Arm ausgeblendet.
#
# Aufruf:
#   source ~/venv_sim/bin/activate
#   unset CYCLONEDDS_URI
#   python g1_dex3_test_szene.py                       # live
#   python g1_dex3_test_szene.py --ohne_fenster --masse 1.5 --hub 0.2 --momentgrenze 0.49
#   python g1_dex3_test_szene.py --matrix alle --json ergebnis.json
#   python g1_dex3_test_szene.py --fenster --kamera oben --zeitlupe 0.25 --masse 1.5 --hub 0.2 \
#          --momentgrenze 0.49 --objekt_x 0.115 --objekt_y -0.06 --folge daumen_zuerst \
#          --oeffnen daumen_zuerst --wegheben 0.1
#   python g1_dex3_test_szene.py --video ergebnisse/videos/test.mp4 --masse 1.5 --hub 0.2 ...

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time

# Offscreen-Rendern fuer --video: EGL ueber die GPU, ohne Bildschirm. Muss vor dem
# ersten Import von mujoco gesetzt sein. Geraet 0 angeben: ohne Angabe scheitert die
# Geraeteauswahl auf diesem Rechner (gemessen 17.12.2026).
if "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

import g1_dex3_szene as szene
from g1_dex3_szene import DAUMEN, N, OEFFNUNGSPHASEN, ZUSTAND_TAKT, ablauf, ablauf_argumente, q_soll

TAKT = 0.01  # 100 Hz Befehlstakt
STOP_DAUER = 1.0

# Domain fuer Laeufe ohne Fenster: getrennt von Domain 0, damit eine laufende
# Live-Szene oder ein Live-Testprogramm nichts davon empfaengt und umgekehrt.
DOMAIN_OHNE_FENSTER = 77

letzter_zustand = None
zustand_lock = threading.Lock()
anzahl_zustaende = 0


def zustand_empfangen(msg):
    global letzter_zustand, anzahl_zustaende
    with zustand_lock:
        letzter_zustand = msg
        anzahl_zustaende += 1


def mode_byte(motor_nr, timeout):
    # Bits 0-3: Motornummer, Bits 4-6: Status (1), Bit 7: timeout
    return (motor_nr & 0x0F) | ((1 & 0x07) << 4) | ((1 if timeout else 0) << 7)


def befehl_fuellen(cmd, ziel, kp, kd, stop, daumen_kraftlos):
    """HandCmd_ fuellen: ziel = 7 Sollwinkel; stop = timeout-Bit, kp = kd = 0.
    daumen_kraftlos: thumb_0/1/2 mit kp = kd = 0 und tau = 0, OHNE timeout-Bit
    (die Bruecke rechnet dann Moment 0); index und middle wie befohlen.
    daumen_kraftlos hat bewusst keinen Standardwert: Bis 17.12.2026 fehlte es im Lauf
    ohne Fenster, dort war die Oeffnung "daumen_kraftlos" daher wirkungslos."""
    for i in range(N):
        c = cmd.motor_cmd[i]
        los = stop or (daumen_kraftlos and i in DAUMEN)
        c.mode = mode_byte(i, stop)
        c.q = 0.0 if stop else ziel[i]
        c.dq = 0.0
        c.tau = 0.0
        c.kp = 0.0 if los else kp
        c.kd = 0.0 if los else kd


# ---------------------------------------------------------------------------
# 1. Live ueber DDS
# ---------------------------------------------------------------------------

def live(args):
    ChannelFactoryInitialize(args.domain, args.schnittstelle)
    pub = ChannelPublisher("rt/dex3/left/cmd", HandCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lf/dex3/left/state", HandState_)
    sub.Init(zustand_empfangen, 0)
    cmd = unitree_hg_msg_dds__HandCmd_()

    print("Teste linke Hand in der Szene. Abbruch mit Strg+C.")
    print(f"kp = {args.kp}, kd = {args.kd}, Folge {args.folge}, Pause {args.pause} s, Hub {args.hub} m")
    print("Die Szene muss mit denselben Ablauf-Argumenten laufen (--folge, --pause, --hub, ...).")
    print("Ablaufuhr: Simulationszeit der Szene (empfangene Zustände x 5 ms).")
    t_start = time.perf_counter()
    rate_start = None
    letzte_ausgabe = -1.0
    phase_alt = None
    t_ende = None
    n_null = None           # Zustandszaehler beim ersten Befehl
    n_vorher = -1
    letzter_neuer = time.perf_counter()
    gemeldet = False

    try:
        while True:
            with zustand_lock:
                n_jetzt = anzahl_zustaende
            if n_null is None:
                n_null = n_jetzt
            t = (n_jetzt - n_null) * ZUSTAND_TAKT      # Simulationszeit seit Ablaufbeginn
            # Kommen keine Zustaende, steht die Ablaufuhr: Szene pausiert oder beendet.
            if n_jetzt != n_vorher:
                n_vorher = n_jetzt
                letzter_neuer = time.perf_counter()
                if gemeldet:
                    print("  >> Zustände kommen wieder, Ablauf läuft weiter")
                    gemeldet = False
            elif not gemeldet and n_jetzt > 0 and time.perf_counter() - letzter_neuer > 2.0:
                print("  >> Seit 2 s kein Zustand: Szene pausiert (Leertaste) oder beendet."
                      " Ablauf wartet. Abbruch mit Strg+C.")
                gemeldet = True
            a = ablauf(t, args)
            if a.ende:
                if t_ende is None:
                    t_ende = t
                if t - t_ende >= STOP_DAUER:
                    break
                phase = "Stop"
            else:
                phase = a.phase
            if phase != phase_alt:
                print(f"\n--- Phase: {phase} ---")
                phase_alt = phase

            ziel = q_soll(a)
            befehl_fuellen(cmd, ziel, args.kp, args.kd, phase == "Stop", a.daumen_kraftlos)
            pub.Write(cmd)

            if rate_start is None and n_jetzt > 0:
                rate_start = (time.perf_counter(), n_jetzt)

            wand = time.perf_counter() - t_start
            if wand - letzte_ausgabe >= 0.5:
                letzte_ausgabe = wand
                with zustand_lock:
                    z = letzter_zustand
                if z is None:
                    print(f"t = {t:5.1f} s   noch kein Zustand empfangen (läuft die Szene?)")
                else:
                    zeile = []
                    for i in range(N):
                        ist = z.motor_state[i].q
                        zeile.append(f"{i}: {math.degrees(ziel[i]):6.1f} -> {math.degrees(ist):6.1f}")
                    print(f"t = {t:5.1f} s   Soll -> Ist in Grad   " + "   ".join(zeile))

            time.sleep(TAKT)
    except KeyboardInterrupt:
        pass
    finally:
        befehl_fuellen(cmd, [0.0] * N, 0.0, 0.0, True, False)
        pub.Write(cmd)
        time.sleep(0.2)
        with zustand_lock:
            n_z = anzahl_zustaende
        print(f"\nFertig. Zustandsnachrichten empfangen: {n_z}")
        if rate_start is not None:
            dauer = time.perf_counter() - rate_start[0]
            if dauer > 1.0:
                print(f"Zustandsrate: {(n_z - rate_start[1]) / dauer:.1f} Nachrichten/s"
                      " (Soll 200 mal Zeitlupe der Szene; Pausen zählen mit)")


# ---------------------------------------------------------------------------
# 2. Ein Lauf ohne Fenster
# ---------------------------------------------------------------------------

_dds_bereit = False


def lauf_ohne_fenster(masse=0.5, reibung=0.6, folge="gestuft", grenze=None, hub=0.0,
                      kp=2.0, kd=0.1, pause=1.0, hubzeit=2.0, haltezeit=5.0, schliesszeit=2.0,
                      verlauf=False, objekt_x=0.118, objekt_y=-0.054, oeffnen="gleichzeitig",
                      oeffnen_pause=1.0, wegheben=0.0, beobachter=None):
    """Ein Ablauf UC-01 ohne Fenster. Gibt ein dict mit Messwerten zurueck.
    beobachter: Objekt mit start(sz, hand, sargs), schritt(data, a) und ende(); es darf nur
    lesen (Fenster, Video). schritt() gibt False zurueck, wenn der Lauf abgebrochen wird."""
    global _dds_bereit
    if not _dds_bereit:
        ChannelFactoryInitialize(DOMAIN_OHNE_FENSTER, "lo")
        _dds_bereit = True

    liste = ["--masse", str(masse), "--reibung", str(reibung), "--folge", folge,
             "--pause", str(pause), "--hub", str(hub), "--hubzeit", str(hubzeit),
             "--haltezeit", str(haltezeit), "--schliesszeit", str(schliesszeit),
             "--objekt_x", str(objekt_x), "--objekt_y", str(objekt_y), "--oeffnen", oeffnen,
             "--oeffnen_pause", str(oeffnen_pause), "--wegheben", str(wegheben)]
    if grenze is not None:
        liste += ["--momentgrenze", str(grenze)]
    sargs = szene.argumente(liste)
    sz = szene.szene_bauen(sargs)
    model, data = sz.model, sz.data
    hand = szene.Hand(model, "left")    # Klasse der Bruecke, unveraendert
    cmd = unitree_hg_msg_dds__HandCmd_()

    tau_max = np.zeros(N)
    proben = []
    naechster_befehl = 0.0
    schritt = 0
    m0 = szene.messen(sz)
    z0 = m0.pos[2]
    start_xy = m0.pos[:2].copy()

    # Kleinster Abstand offene Hand - Objekt zu Beginn (negativ = Durchdringung)
    fromto = np.zeros(6)
    abstand = min(szene.mujoco.mj_geomDistance(model, data, int(g), sz.og, 0.05, fromto)
                  for g in sz.hand_geoms)
    j1 = szene.mujoco.mj_name2id(model, szene.mujoco.mjtObj.mjOBJ_JOINT, "left_hand_thumb_1_joint")
    q1_adr = int(model.jnt_qposadr[j1])

    abgebrochen = False
    if beobachter is not None:
        beobachter.start(sz, hand, sargs)
    while True:
        if data.time >= naechster_befehl - 1e-9:
            a = ablauf(data.time, sargs)
            if a.ende:
                break
            befehl_fuellen(cmd, q_soll(a), kp, kd, False, a.daumen_kraftlos)
            hand.befehl_empfangen(cmd)
            naechster_befehl += TAKT
        hand.steuern(data)
        szene.mujoco.mj_step(model, data)
        a = ablauf(data.time, sargs)
        szene.festhalten(data, sz, a.hub, a.v_hub)
        kraft = np.abs(data.actuator_force[hand.aktor_id])
        np.maximum(tau_max, kraft, out=tau_max)
        schritt += 1
        if schritt % 5 == 0:
            m = szene.messen(sz)
            m.q_thumb1 = float(data.qpos[q1_adr])
            proben.append((data.time, a.phase, m, a.hub))
        if beobachter is not None and beobachter.schritt(data, a) is False:
            abgebrochen = True
            break

    if beobachter is not None:
        beobachter.ende()
    if abgebrochen:
        return None
    r = auswerten(proben, sz, masse, hub, tau_max, hand, z0, start_xy, verlauf)
    r["abstand_start_mm"] = float(abstand * 1000)
    r.update(objekt_x=objekt_x, objekt_y=objekt_y, oeffnen=oeffnen, wegheben_m=wegheben)
    return r


# ---------------------------------------------------------------------------
# Darstellung: Fenster (--fenster) und Video (--video). Beide lesen nur.
# ---------------------------------------------------------------------------

PHASE_ANZEIGE = {
    "Offen": "Offen", "Schliessen": "Schliessen", "Finger": "Schliessen", "Pause": "Schliessen",
    "Daumen": "Schliessen", "Anziehen": "Schliessen", "Heben": "Heben", "Oben": "Halten",
    "Halten": "Halten", "Senken": "Absetzen", "Absetzen": "Absetzen", "Oeffnen": "Oeffnen",
    "OeffnenDaumen": "Oeffnen", "OeffnenFinger": "Oeffnen", "OeffnenPause": "Oeffnen",
    "DaumenKraftlos": "Oeffnen", "Ruhe": "Ruhe", "Weg": "Wegheben", "Nachher": "Wegheben",
}


def darstellung_einrichten(sz):
    """Nur Darstellung, keine Physik: Objekt halb durchsichtig, rechter Arm unsichtbar
    (sonst verdeckt er die Seitenansicht), Kontaktpfeile gut sichtbar skaliert."""
    mj = szene.mujoco
    m = sz.model
    m.geom_rgba[sz.og, 3] = 0.45
    for g in range(m.ngeom):
        b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if b.startswith("right_"):
            m.geom_rgba[g, 3] = 0.0
    # Pfeillaenge = Kraft * map.force / meanmass, hier 2 cm je N (je Kontakt 2-5 N);
    # kleiner verschwinden die Pfeile in den Fingern. Pfeile rot, gegen den tuerkisen Zylinder.
    m.vis.map.force = 0.02 * m.stat.meanmass
    m.vis.rgba.contactforce[:] = [0.95, 0.15, 0.1, 1.0]
    m.vis.scale.forcewidth = 0.06
    m.vis.scale.contactwidth = 0.08
    m.vis.scale.contactheight = 0.02
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1920)
    m.vis.global_.offheight = max(m.vis.global_.offheight, 1080)


def optionen_kontakte(opt):
    mj = szene.mujoco
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
    opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = 0


def kamera_setzen(cam, art, sz, hub):
    """oben: senkrecht von oben auf Hand und Zylinder; seite: von der Palmseite (-y) auf
    Daumen und Zylinder. Beide folgen dem Hub in z."""
    o, h = sz.obj_mitte, sz.hand_pos
    if art == "oben":
        cam.lookat[:] = [(o[0] + h[0] + 0.08) / 2 + 0.01, (o[1] + h[1]) / 2 - 0.01, o[2] + hub]
        cam.distance = 0.42
        cam.azimuth = 0.0
        cam.elevation = -90.0
    elif art == "seite":
        cam.lookat[:] = [o[0] - 0.03, o[1], o[2] + hub]
        cam.distance = 0.48
        cam.azimuth = 90.0
        cam.elevation = -8.0


def anzeige_werte(sz, hand, sargs, data, a, mit_daumen=False):
    """Zwei Spalten (Bezeichnungen, Werte) fuer die Einblendung."""
    m = szene.messen(sz)
    grenze = "Modell" if sargs.momentgrenze is None else f"{sargs.momentgrenze:g} Nm"
    links = ["Zeit", "Phase", "Masse", "mu", "Momentgrenze", "Summe Fn", "Kippung", "Kontakte Hand"]
    rechts = [f"{data.time:5.2f} s", PHASE_ANZEIGE.get(a.phase, a.phase), f"{sargs.masse:g} kg",
              f"{sargs.reibung:g}", grenze, f"{m.kraft_hand:5.1f} N", f"{m.kipp:4.1f} Grad",
              f"{m.n_hand}"]
    if mit_daumen:
        i = 1   # thumb_1
        links += ["thumb_1 Winkel", "thumb_1 Moment"]
        rechts += [f"{math.degrees(data.qpos[hand.qpos_adr[i]]):6.1f} Grad",
                   f"{data.actuator_force[hand.aktor_id[i]]:+5.2f} Nm"]
    return "\n".join(links), "\n".join(rechts)


class Fenster:
    """MuJoCo-Fenster (passiv) mit Zeitlupe; zeichnet etwa 60-mal je Sekunde Wanduhr."""

    def __init__(self, kamera="oben", zeitlupe=1.0):
        self.kamera = kamera
        self.zeitlupe = zeitlupe
        self.pause = False

    def _taste(self, code):
        if code == 32:   # Leertaste
            self.pause = not self.pause

    def start(self, sz, hand, sargs):
        import mujoco.viewer
        self.sz, self.hand, self.sargs = sz, hand, sargs
        darstellung_einrichten(sz)
        self.viewer = mujoco.viewer.launch_passive(sz.model, sz.data, key_callback=self._taste)
        optionen_kontakte(self.viewer.opt)
        kamera_setzen(self.viewer.cam, self.kamera, sz, 0.0)
        self.wand_null = time.perf_counter()
        self.sim_null = sz.data.time
        self.letztes_bild = 0.0

    def _zeigen(self, data, a):
        mj = szene.mujoco
        if self.kamera != "frei":
            kamera_setzen(self.viewer.cam, self.kamera, self.sz, a.hub)
        links, rechts = anzeige_werte(self.sz, self.hand, self.sargs, data, a, mit_daumen=True)
        self.viewer.set_texts((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, links, rechts))
        self.viewer.sync()

    def schritt(self, data, a):
        if not self.viewer.is_running():
            return False
        while self.pause and self.viewer.is_running():
            self._zeigen(data, a)
            time.sleep(0.03)
            self.wand_null = time.perf_counter()
            self.sim_null = data.time
        jetzt = time.perf_counter()
        if jetzt - self.letztes_bild >= 1 / 60:
            self._zeigen(data, a)
            self.letztes_bild = jetzt
        rest = self.wand_null + (data.time - self.sim_null) / self.zeitlupe - time.perf_counter()
        if rest > 0:
            time.sleep(rest)
        return True

    def ende(self):
        print("Lauf fertig. Fenster schliessen zum Beenden.")
        self.ende_offen = True

    def offen_halten(self):
        # nach dem Lauf: Endzustand stehen lassen, bis das Fenster geschlossen wird
        while self.viewer.is_running():
            self.viewer.sync()
            time.sleep(0.05)
        self.viewer.close()


class Video:
    """Offscreen-Video: oben und Seite nebeneinander, je B x H, Einblendung wie im Fenster
    plus thumb_1 Winkel und Moment, Kontaktkraefte als Pfeile. Bilder per Pipe an ffmpeg
    (libx264, yuv420p, faststart: auf Handy und Laptop abspielbar)."""

    B, H, FPS = 960, 540, 30

    def __init__(self, pfad, tempo=1.0):
        self.pfad = pfad
        self.tempo = tempo
        self.bilder = 0

    def start(self, sz, hand, sargs):
        mj = szene.mujoco
        self.sz, self.hand, self.sargs = sz, hand, sargs
        darstellung_einrichten(sz)
        m = sz.model
        B, H = self.B, self.H
        self.gl = mj.GLContext(2 * B, H)
        self.gl.make_current()
        self.con = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mj.MjvScene(m, maxgeom=20000)
        self.opt = mj.MjvOption()
        optionen_kontakte(self.opt)
        self.pert = mj.MjvPerturb()
        self.cams = {"oben": mj.MjvCamera(), "seite": mj.MjvCamera()}
        self.rgb = np.zeros((H, 2 * B, 3), dtype=np.uint8)
        ordner = os.path.dirname(os.path.abspath(self.pfad))
        os.makedirs(ordner, exist_ok=True)
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{2 * B}x{H}", "-r", str(self.FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-profile:v", "high",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.pfad],
            stdin=subprocess.PIPE)
        self.naechstes = 0.0
        self.takt = self.tempo / self.FPS     # Simulationszeit je Videobild

    def schritt(self, data, a):
        if data.time + 1e-9 < self.naechstes:
            return True
        self.naechstes += self.takt
        mj = szene.mujoco
        B, H = self.B, self.H
        links, rechts = anzeige_werte(self.sz, self.hand, self.sargs, data, a, mit_daumen=True)
        for i, art in enumerate(("oben", "seite")):
            cam = self.cams[art]
            kamera_setzen(cam, art, self.sz, a.hub)
            rect = mj.MjrRect(i * B, 0, B, H)
            mj.mjv_updateScene(self.sz.model, data, self.opt, self.pert, cam,
                               mj.mjtCatBit.mjCAT_ALL, self.scn)
            mj.mjr_render(rect, self.scn, self.con)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect,
                           links, rechts, self.con)
            mj.mjr_overlay(mj.mjtFont.mjFONT_BIG, mj.mjtGridPos.mjGRID_TOPRIGHT, rect,
                           "Oben" if art == "oben" else "Seite", "", self.con)
        mj.mjr_readPixels(self.rgb, None, mj.MjrRect(0, 0, 2 * B, H), self.con)
        self.ff.stdin.write(np.flipud(self.rgb).tobytes())
        self.bilder += 1
        return True

    def ende(self):
        self.ff.stdin.close()
        self.ff.wait()
        self.con.free()
        self.gl.free()
        print(f"Video: {self.pfad}, {self.bilder} Bilder, {self.bilder / self.FPS:.1f} s"
              f" (Tempo {self.tempo:g})")


def auswerten(proben, sz, masse, hub, tau_max, hand, z0, start_xy, verlauf):
    def phase(name):
        return [p for p in proben if p[1] == name]

    def ende_von(name):
        ph = phase(name)
        return ph[-1][2] if ph else None

    def anfang_von(name):
        ph = phase(name)
        return ph[0][2] if ph else None

    r = {"masse": masse, "hub_m": hub}
    anz = ende_von("Anziehen")
    r["schliessen_verschub_mm"] = float(np.linalg.norm(anz.pos[:2] - start_xy) * 1000)
    r["schliessen_kipp_grad"] = anz.kipp
    r["schliessen_kontakte"] = anz.n_hand
    halt = "Oben" if hub > 0 else "Halten"
    ph = phase(halt)
    a0 = anfang_von(halt)
    e0 = ende_von(halt)
    r["halten_absinken_mm"] = float((a0.rel_z - e0.rel_z) * 1000)
    r["halten_kipp_max_grad"] = max(p[2].kipp for p in ph)
    r["halten_kontakte_min"] = min(p[2].n_hand for p in ph)
    r["halten_kontakte_mittel"] = float(np.mean([p[2].n_hand for p in ph]))
    r["halten_normalkraft_N"] = float(np.mean([p[2].kraft_hand for p in ph]))
    r["halten_tischkraft_N"] = float(np.mean([p[2].kraft_tisch for p in ph]))
    r["halten_verschub_mm"] = float(np.linalg.norm(e0.pos - a0.pos) * 1000)
    if hub > 0:
        # Absinken vom Ende Anziehen (Objekt noch am Tisch) bis Ende Oben
        r["absinken_gesamt_mm"] = float((anz.rel_z - e0.rel_z) * 1000)
        r["objekt_hub_mm"] = float((e0.pos[2] - z0) * 1000)
        r["tischkontakte_oben"] = max(p[2].n_tisch for p in ph)
        tiefst = min(p[2].rel_z for p in proben if p[1] in ("Heben", "Oben"))
        r["gefallen"] = bool((anz.rel_z - tiefst) > 0.030)
    r["offen_kontakte_max"] = max(p[2].n_hand for p in phase("Offen"))
    # Oeffnungsphase: vom letzten Wert vor dem Oeffnen bis zum Ende der Ruhe
    i_auf = next(i for i, p in enumerate(proben) if p[1] in OEFFNUNGSPHASEN)
    vor_auf = proben[max(i_auf - 1, 0)][2]
    ende = ende_von("Ruhe")
    r["oeffnen_verschub_mm"] = float(np.linalg.norm(ende.pos[:2] - vor_auf.pos[:2]) * 1000)
    r["oeffnen_verschub_max_mm"] = float(max(
        np.linalg.norm(p[2].pos[:2] - vor_auf.pos[:2]) for p in proben[i_auf:] if p[1] != "Weg"
        and p[1] != "Nachher") * 1000)
    r["oeffnen_kipp_max_grad"] = max(p[2].kipp for p in proben[i_auf:] if p[1] not in ("Weg", "Nachher"))
    r["ende_kraft_hand_N"] = ende.kraft_hand
    r["ende_thumb1_grad"] = float(np.degrees(ende.q_thumb1))
    r["ende_xy_verschub_mm"] = float(np.linalg.norm(ende.pos[:2] - start_xy) * 1000)
    nach = ende_von("Nachher")
    if nach is not None:
        r["nach_kipp_grad"] = nach.kipp
        r["nach_kontakte_hand"] = nach.n_hand
        r["nach_kontakte_tisch"] = nach.n_tisch
        r["nach_verschub_mm"] = float(np.linalg.norm(nach.pos - ende.pos) * 1000)
        r["weg_kontakte_max"] = max(p[2].n_hand for p in proben if p[1] in ("Weg", "Nachher"))
    r["ende_kipp_grad"] = ende.kipp
    r["ende_kontakte_hand"] = ende.n_hand
    r["ende_kontakte_tisch"] = ende.n_tisch
    r["ende_tischkraft_N"] = ende.kraft_tisch
    r["ende_dz_mm"] = float((ende.pos[2] - z0) * 1000)
    r["tau_max_Nm"] = [float(x) for x in tau_max]
    r["grenze_Nm"] = [float(x) for x in hand.m_max]
    r["tau_ok"] = bool(np.all(tau_max <= hand.m_max + 1e-9))
    if verlauf:
        r["verlauf"] = [(round(t, 2), ph_, round(m.rel_z * 1000, 2), round(m.kipp, 2), m.n_hand,
                         round(m.kraft_hand, 1), m.n_tisch, round(h * 1000, 1))
                        for (t, ph_, m, h) in proben[::10]]
    return r


# ---------------------------------------------------------------------------
# 3. Testmatrix
# ---------------------------------------------------------------------------

GRENZEN = {"Modell": None, "0,49": 0.49, "0,76": 0.76, "1,498": 1.498}
FINGERNAMEN = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]


def bewerten(r):
    """Kriterien (Erwartungswerte aus dem Auftrag vom 17.12.2026):
    folgt: kein Fall, Objekt am Ende der Haltephase oben mindestens 95 % des Hubs ueber Start;
    halten: Absinken relativ zur Hand in der Haltephase <= 2 mm;
    absetzen: nach dem Oeffnen Kippung <= 5 Grad, 0 Kontakte Hand, Objekt auf dem Tisch."""
    if r["hub_m"] > 0:
        r["folgt"] = bool((not r["gefallen"]) and r["objekt_hub_mm"] >= 0.95 * r["hub_m"] * 1000)
        r["halten_ok"] = bool(r["folgt"] and r["halten_absinken_mm"] <= 2.0)
    r["absetzen_ok"] = bool(r["ende_kipp_grad"] <= 5.0 and r["ende_kontakte_hand"] == 0
                            and r["ende_kontakte_tisch"] > 0)
    r["offen_frei"] = bool(r["offen_kontakte_max"] == 0 and r["abstand_start_mm"] > 0.0)
    if "nach_kipp_grad" in r:
        # TF-003-05: nach dem Wegheben steht das Objekt aufrecht auf dem Tisch, Hand frei,
        # Verschub durch das Wegheben hoechstens 5 mm (Kriterium von mir)
        r["weg_ok"] = bool(r["nach_kipp_grad"] <= 5.0 and r["nach_kontakte_hand"] == 0
                           and r["nach_kontakte_tisch"] > 0 and r["nach_verschub_mm"] <= 5.0)
    return r


def matrix(teil, folge_haupt, aus_json):
    cache = {}

    def lauf(masse, mu, folge, grenze_name, hub):
        key = (masse, mu, folge, grenze_name, hub)
        if key not in cache:
            t0 = time.perf_counter()
            r = lauf_ohne_fenster(masse=masse, reibung=mu, folge=folge,
                                  grenze=GRENZEN[grenze_name], hub=hub)
            r.update(mu=mu, folge=folge, grenze=grenze_name)
            cache[key] = bewerten(r)
            print(f"  Lauf {len(cache):3d}: {masse:4.2f} kg  mu {mu}  {folge:12s} Grenze {grenze_name:6s}"
                  f" Hub {hub}  ({time.perf_counter() - t0:4.1f} s)", flush=True)
        return cache[key]

    zeilen = []
    if teil in ("vorversuche", "alle"):
        for g, tf in (("Modell", "TF-009-04"), ("0,76", "TF-009-02"), ("0,49", "TF-009-01")):
            for masse in (0.5, 1.5):
                for folge in ("gleichzeitig", "gestuft"):
                    zeilen.append((f"Vorversuch {tf}", lauf(masse, 0.6, folge, g, 0.0)))
    f = folge_haupt
    if teil in ("haupt", "alle"):
        H = 0.20
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-001-01", lauf(1.5, 0.6, f, g, H)))
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-001-02", lauf(1.4, 0.6, f, g, H)))
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-001-03", lauf(1.6, 0.6, f, g, H)))
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-002-01", lauf(1.5, 0.6, f, g, H)))
        for masse in (1.4, 1.6):
            for g in ("Modell", "0,49"):
                zeilen.append(("TF-002-05", lauf(masse, 0.6, f, g, H)))
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-003-01", lauf(1.5, 0.6, f, g, H)))
        for g in ("Modell", "0,49"):
            zeilen.append(("TF-003-02", lauf(0.5, 0.6, f, g, H)))
        for tf, g in (("TF-009-01", "0,49"), ("TF-009-02", "0,76"), ("TF-009-03", "1,498"),
                      ("TF-009-04", "Modell")):
            zeilen.append((tf, lauf(1.5, 0.6, f, g, H)))
        for tf, mu in (("TF-006-02", 0.3), ("TF-006-03", 0.5), ("TF-006-04", 0.8)):
            for g in ("0,49", "Modell"):
                zeilen.append((tf, lauf(1.5, mu, f, g, H)))
    if teil in ("massen", "alle"):
        for g in ("0,49", "0,76", "1,498", "Modell"):
            for k in range(1, 13):
                zeilen.append(("TF-001-04", lauf(round(0.25 * k, 2), 0.6, f, g, 0.20)))

    # TF-009-05 ueber alle Laeufe
    tau_max = np.zeros(N)
    alle_ok = True
    for r in cache.values():
        np.maximum(tau_max, r["tau_max_Nm"], out=tau_max)
        alle_ok = alle_ok and r["tau_ok"]

    print("\nTestfall | Masse kg | mu | Folge | Grenze | Schliessen Verschub mm / Kipp | "
          "Halten Absinken mm | Kipp max | Kontakte min | Fn N | Objekthub mm | folgt | halten<=2mm | "
          "Ende Kipp / Kontakte | tau max je Finger Nm")
    for tf, r in zeilen:
        hub_txt = f"{r['objekt_hub_mm']:.0f}" if r["hub_m"] > 0 else "-"
        folgt = ("ja" if r["folgt"] else "NEIN") if r["hub_m"] > 0 else "-"
        halt = ("ja" if r["halten_ok"] else "NEIN") if r["hub_m"] > 0 else "-"
        print(f"{tf} | {r['masse']} | {r['mu']} | {r['folge']} | {r['grenze']} | "
              f"{r['schliessen_verschub_mm']:.1f} / {r['schliessen_kipp_grad']:.1f} | "
              f"{r['halten_absinken_mm']:.2f} | {r['halten_kipp_max_grad']:.1f} | {r['halten_kontakte_min']} | "
              f"{r['halten_normalkraft_N']:.0f} | {hub_txt} | {folgt} | {halt} | "
              f"{r['ende_kipp_grad']:.1f} / {r['ende_kontakte_hand']} | "
              + " ".join(f"{x:.2f}" for x in r["tau_max_Nm"]))
    print("\nTF-009-05: groesstes |tau_est| je Gelenk ueber alle Laeufe:")
    for i in range(N):
        print(f"  {FINGERNAMEN[i]:9s} {tau_max[i]:.3f} Nm")
    print(f"  In jedem Lauf <= Grenze des Laufs: {'ja' if alle_ok else 'NEIN'}")

    if aus_json:
        with open(aus_json, "w", encoding="utf-8") as fh:
            json.dump({"zeilen": [(tf, r) for tf, r in zeilen],
                       "tf_009_05": {"tau_max_Nm": tau_max.tolist(), "alle_ok": alle_ok}},
                      fh, indent=1, ensure_ascii=False)
        print(f"JSON: {aus_json}")


# ---------------------------------------------------------------------------
# 4. Nachtest Absetzen (Stufe 3b): Stufen A bis F, Momentgrenze 0,49 Nm, mu 0,6
# ---------------------------------------------------------------------------

STANDARD_POS = (0.118, -0.054)
FOLGEN = ("gleichzeitig", "gestuft", "daumen_zuerst")
OEFFNUNGEN = ("gleichzeitig", "daumen_zuerst", "finger_zuerst", "daumen_kraftlos",
              "finger_dann_daumen_kraftlos")
BISHER = (STANDARD_POS, "gestuft", "gleichzeitig")     # Vergleichsfall


def _txt(r):
    """Eine Ergebniszeile fuer die Ausgabe."""
    hub = f"{r['objekt_hub_mm']:.0f}" if r["hub_m"] > 0 else "-"
    folgt = ("ja" if r.get("folgt") else "NEIN") if r["hub_m"] > 0 else "-"
    halt = ("ja" if r.get("halten_ok") else "NEIN") if r["hub_m"] > 0 else "-"
    t = (f"{r['masse']:.2f} kg | mu {r['mu']} | x {r['objekt_x']:.3f} y {r['objekt_y']:.3f} | "
         f"{r['folge']} | {r['oeffnen']} | Abstand {r['abstand_start_mm']:.1f} mm | "
         f"Schliessen {r['schliessen_verschub_mm']:.1f} mm / {r['schliessen_kipp_grad']:.1f} Grad | "
         f"Fn {r['halten_normalkraft_N']:.0f} N | Absinken {r['halten_absinken_mm']:.2f} mm | "
         f"Hub {hub} mm | folgt {folgt} | halten {halt} | "
         f"Oeffnen Verschub {r['oeffnen_verschub_mm']:.1f} mm (max {r['oeffnen_verschub_max_mm']:.1f}) | "
         f"Ende {r['ende_kipp_grad']:.1f} Grad / {r['ende_kontakte_hand']} Kontakte / "
         f"{r['ende_kraft_hand_N']:.1f} N | thumb_1 {r['ende_thumb1_grad']:.1f} Grad | "
         f"aufrecht+frei {'ja' if r['absetzen_ok'] else 'NEIN'}")
    if "nach_kipp_grad" in r:
        t += (f" | nach Wegheben: Verschub {r['nach_verschub_mm']:.1f} mm, Kipp {r['nach_kipp_grad']:.1f},"
              f" Kontakte {r['nach_kontakte_hand']}, {'ja' if r['weg_ok'] else 'NEIN'}")
    return t


def alles_ok(r):
    return bool(r.get("folgt", True) and r.get("halten_ok", True) and r["absetzen_ok"])


def rang(r):
    """Reihung der Kombinationen: erst bestanden (folgt, halten, aufrecht und frei),
    dann kleinster Verschub in der Oeffnungsphase, dann kleinste Kippung am Ende."""
    return (not alles_ok(r), r["oeffnen_verschub_mm"], r["ende_kipp_grad"])


def matrix_absetzen(ordner):
    import os
    os.makedirs(ordner, exist_ok=True)
    G = 0.49
    cache = {}
    alle = {}

    def lauf(masse, pos, folge, oeffnen, mu=0.6, hub=0.20, wegheben=0.0):
        key = (round(masse, 3), round(pos[0], 4), round(pos[1], 4), folge, oeffnen, mu, hub, wegheben)
        if key not in cache:
            t0 = time.perf_counter()
            r = lauf_ohne_fenster(masse=masse, reibung=mu, folge=folge, grenze=G, hub=hub,
                                  objekt_x=pos[0], objekt_y=pos[1], oeffnen=oeffnen,
                                  wegheben=wegheben)
            r.update(mu=mu, folge=folge, grenze="0,49")
            cache[key] = bewerten(r)
            print(f"    Lauf {len(cache):3d} ({time.perf_counter() - t0:3.1f} s)", flush=True)
        return cache[key]

    def stufe(name, zeilen):
        print(f"\n=== {name} ===")
        for tf, r in zeilen:
            print(f"{tf} | {_txt(r)}")
        alle[name] = [(tf, r) for tf, r in zeilen]
        with open(os.path.join(ordner, "stufe3b.json"), "w", encoding="utf-8") as fh:
            json.dump(alle, fh, indent=1, ensure_ascii=False)

    # --- Stufe A: Positionsraster ---
    print("Stufe A: Positionsraster", flush=True)
    xs = [round(0.105 + 0.01 * i, 3) for i in range(5)]
    ys = [round(-0.054 - 0.006 * i, 3) for i in range(4)]
    zeilen = [("A bisher", lauf(1.5, STANDARD_POS, "gestuft", "gleichzeitig"))]
    for x in xs:
        for y in ys:
            zeilen.append(("A Raster", lauf(1.5, (x, y), "gestuft", "gleichzeitig")))
    stufe("Stufe A", zeilen)
    raster = [r for tf, r in zeilen if tf == "A Raster"]
    aussortiert = [r for r in raster if not r["offen_frei"]]
    gueltig = [r for r in raster if r["offen_frei"]]
    print("Aussortiert (Kontakt mit offener Hand): "
          + ", ".join(f"({r['objekt_x']:.3f}, {r['objekt_y']:.3f}) Abstand {r['abstand_start_mm']:.1f} mm"
                      for r in aussortiert))
    frei = sorted([r for r in gueltig if r["absetzen_ok"]], key=lambda r: r["schliessen_verschub_mm"])
    rest = sorted([r for r in gueltig if not r["absetzen_ok"]], key=lambda r: r["schliessen_verschub_mm"])
    beste = []
    for r in frei + rest:
        pos = (r["objekt_x"], r["objekt_y"])
        if pos != STANDARD_POS and pos not in beste:
            beste.append(pos)
        if len(beste) == 3:
            break
    print(f"Beste Positionen (Hand frei zuerst, dann kleinster Verschub): {beste}"
          f"  davon mit freier Hand: {sum(1 for r in frei if (r['objekt_x'], r['objekt_y']) in beste)}")
    positionen = beste + [STANDARD_POS]

    # --- Stufe B: 4 Positionen x 3 Schliessfolgen x 5 Oeffnungen, 1,5 kg ---
    print("Stufe B: 60 Laeufe", flush=True)
    zeilen = []
    for pos in positionen:
        for f in FOLGEN:
            for o in OEFFNUNGEN:
                zeilen.append(("TF-003-01 / TF-009-01", lauf(1.5, pos, f, o)))
    stufe("Stufe B", zeilen)
    kombi = sorted([r for _, r in zeilen], key=rang)
    def k(r):
        return ((r["objekt_x"], r["objekt_y"]), r["folge"], r["oeffnen"])
    beste_b = [k(r) for r in kombi]
    print("Reihung Stufe B (beste zuerst):")
    for i, r in enumerate(kombi[:10]):
        print(f"  {i + 1}. {k(r)}  bestanden {alles_ok(r)}  Oeffnen-Verschub {r['oeffnen_verschub_mm']:.1f} mm"
              f"  Ende {r['ende_kipp_grad']:.1f} Grad / {r['ende_kontakte_hand']}")
    print(f"  bestanden: {sum(1 for r in kombi if alles_ok(r))} von {len(kombi)}")

    # --- Stufe C: 0,5 kg fuer die 5 besten und den bisherigen Fall ---
    print("Stufe C", flush=True)
    zeilen = [("TF-003-02", lauf(0.5, *kb)) for kb in beste_b[:5]]
    zeilen.append(("TF-003-02 bisher", lauf(0.5, *BISHER)))
    stufe("Stufe C", zeilen)

    # --- Stufe D: Massenreihe fuer die 3 besten und den bisherigen Fall ---
    print("Stufe D", flush=True)
    zeilen = []
    for kb in beste_b[:3] + [BISHER]:
        for i in range(1, 13):
            zeilen.append(("TF-001-04" + (" bisher" if kb == BISHER else ""), lauf(round(0.25 * i, 2), *kb)))
    stufe("Stufe D", zeilen)
    print("TF-009-06 (0,49 Nm):")
    for kb in beste_b[:3] + [BISHER]:
        reihe = [r for _, r in zeilen if k(r) == kb]
        reihe.sort(key=lambda r: r["masse"])
        folgt = [r["masse"] for r in reihe if r.get("folgt") and r.get("halten_ok")]
        hoechste = max(folgt) if folgt else None
        erst_nicht = next((r["masse"] for r in reihe if not (r.get("folgt") and r.get("halten_ok"))), None)
        erst_unfrei = next((r["masse"] for r in reihe if not r["absetzen_ok"]), None)
        print(f"  {kb}: hoechste Masse gehoben und gehalten {hoechste} kg, erstes Versagen Heben {erst_nicht} kg,"
              f" erste Masse Hand nicht frei {erst_unfrei} kg")

    # --- Stufe E: Reibung und Lageabweichung fuer die beste Kombination ---
    print("Stufe E", flush=True)
    zeilen = []
    for kb, zus in ((beste_b[0], ""), (BISHER, " bisher")):
        (px, py), f, o = kb
        for tf, mu in (("TF-006-02", 0.3), ("TF-006-03", 0.5), ("TF-006-04", 0.8)):
            zeilen.append((tf + zus, lauf(1.5, (px, py), f, o, mu=mu)))
        for dy in (0.01, -0.01, 0.02, -0.02):
            zeilen.append((f"TF-007-01 seitlich {dy * 100:+.0f} cm" + zus,
                           lauf(1.5, (px, round(py + dy, 4)), f, o)))
        for dx in (0.01, -0.01):
            zeilen.append((f"TF-007-02 vor/zurueck {dx * 100:+.0f} cm" + zus,
                           lauf(1.5, (round(px + dx, 4), py), f, o)))
        for dx, dy in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
            zeilen.append((f"TF-007-03 mu 0,3 Versatz x {dx * 100:+.0f} y {dy * 100:+.0f} cm" + zus,
                           lauf(1.5, (round(px + dx, 4), round(py + dy, 4)), f, o, mu=0.3)))
    stufe("Stufe E", zeilen)

    # --- Stufe F: Freigabe, dann Hand 0,10 m wegheben ---
    print("Stufe F", flush=True)
    zeilen = [("TF-003-05", lauf(1.5, *beste_b[0], wegheben=0.10)),
              ("TF-003-05 bisher", lauf(1.5, *BISHER, wegheben=0.10))]
    stufe("Stufe F", zeilen)
    print(f"\nLaeufe gesamt: {len(cache)}. JSON: {os.path.join(ordner, 'stufe3b.json')}")


def massen_alle(ordner, teil, anzahl):
    """Zusatz zu Stufe D: Massen 0,5 bis 1,25 kg fuer alle 60 Kombinationen aus Stufe B
    (Positionen aus stufe3b.json). Aufteilbar auf mehrere Prozesse: teil von anzahl."""
    import os
    with open(os.path.join(ordner, "stufe3b.json"), encoding="utf-8") as fh:
        b = json.load(fh)["Stufe B"]
    kombis = [((r["objekt_x"], r["objekt_y"]), r["folge"], r["oeffnen"]) for _, r in b]
    zeilen = []
    for i, (pos, f, o) in enumerate(kombis):
        if i % anzahl != teil:
            continue
        for masse in (0.5, 0.75, 1.0, 1.25):
            r = lauf_ohne_fenster(masse=masse, reibung=0.6, folge=f, grenze=0.49, hub=0.20,
                                  objekt_x=pos[0], objekt_y=pos[1], oeffnen=o)
            r.update(mu=0.6, folge=f, grenze="0,49")
            zeilen.append(("TF-001-04 Zusatz", bewerten(r)))
            print(f"{_txt(r)}", flush=True)
    with open(os.path.join(ordner, f"massen_alle_{teil}.json"), "w", encoding="utf-8") as fh:
        json.dump(zeilen, fh, indent=1, ensure_ascii=False)


def stufen_kombi(ordner, pos, folge, oeffnen, dateiname="stufe3b_kombi.json"):
    """Stufen C bis F fuer eine vorgegebene Kombination (Nachrechnung mit der Kombination,
    die nach der Massenreihe ueber alle 60 Kombinationen am besten freigibt)."""
    import os
    G = 0.49
    kb = (pos, folge, oeffnen)
    out = {}

    def lauf(masse, p_, f, o, mu=0.6, wegheben=0.0):
        r = lauf_ohne_fenster(masse=masse, reibung=mu, folge=f, grenze=G, hub=0.20,
                              objekt_x=p_[0], objekt_y=p_[1], oeffnen=o, wegheben=wegheben)
        r.update(mu=mu, folge=f, grenze="0,49")
        return bewerten(r)

    def stufe(name, zeilen):
        print(f"\n=== {name} ===")
        for tf, r in zeilen:
            print(f"{tf} | {_txt(r)}", flush=True)
        out[name] = zeilen
        with open(os.path.join(ordner, dateiname), "w", encoding="utf-8") as fh:
            json.dump({"kombination": [list(pos), folge, oeffnen], **out}, fh, indent=1, ensure_ascii=False)

    stufe("Stufe C", [("TF-003-02", lauf(0.5, *kb))])
    zeilen = [("TF-001-04", lauf(round(0.25 * i, 2), *kb)) for i in range(1, 13)]
    stufe("Stufe D", zeilen)
    folgt = [r["masse"] for _, r in zeilen if r.get("folgt") and r.get("halten_ok")]
    erst_nicht = next((r["masse"] for _, r in zeilen if not (r.get("folgt") and r.get("halten_ok"))), None)
    erst_unfrei = next((r["masse"] for _, r in zeilen if not r["absetzen_ok"]), None)
    print(f"TF-009-06 {kb}: hoechste Masse gehoben und gehalten {max(folgt) if folgt else None} kg,"
          f" erstes Versagen Heben {erst_nicht} kg, erste Masse Hand nicht frei {erst_unfrei} kg")
    (px, py), f, o = kb
    zeilen = []
    for tf, mu in (("TF-006-02", 0.3), ("TF-006-03", 0.5), ("TF-006-04", 0.8)):
        zeilen.append((tf, lauf(1.5, (px, py), f, o, mu=mu)))
    for dy in (0.01, -0.01, 0.02, -0.02):
        zeilen.append((f"TF-007-01 seitlich {dy * 100:+.0f} cm", lauf(1.5, (px, round(py + dy, 4)), f, o)))
    for dx in (0.01, -0.01):
        zeilen.append((f"TF-007-02 vor/zurueck {dx * 100:+.0f} cm", lauf(1.5, (round(px + dx, 4), py), f, o)))
    for dx, dy in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
        zeilen.append((f"TF-007-03 mu 0,3 Versatz x {dx * 100:+.0f} y {dy * 100:+.0f} cm",
                       lauf(1.5, (round(px + dx, 4), round(py + dy, 4)), f, o, mu=0.3)))
    stufe("Stufe E", zeilen)
    stufe("Stufe F", [("TF-003-05 1,5 kg", lauf(1.5, *kb, wegheben=0.10)),
                      ("TF-003-05 1,0 kg", lauf(1.0, *kb, wegheben=0.10)),
                      ("TF-003-05 1,0 kg bisher", lauf(1.0, *BISHER, wegheben=0.10)),
                      ("TF-003-05 0,5 kg bisher", lauf(0.5, *BISHER, wegheben=0.10))])


KRAFTLOS = ("daumen_kraftlos", "finger_dann_daumen_kraftlos")


def _lauf_aus_zeile(r):
    """Lauf mit den Bedingungen einer gespeicherten Ergebniszeile (fuer die Nachrechnung)."""
    g = GRENZEN[r["grenze"]]
    n = lauf_ohne_fenster(masse=r["masse"], reibung=r["mu"], folge=r["folge"], grenze=g,
                          hub=r["hub_m"], objekt_x=r["objekt_x"], objekt_y=r["objekt_y"],
                          oeffnen=r["oeffnen"], wegheben=r.get("wegheben_m", 0.0))
    n.update(mu=r["mu"], folge=r["folge"], grenze=r["grenze"])
    return bewerten(n)


def kraftlos_nachrechnen(alt, neu, prozesse=4):
    """Nach der Fehlerbehebung vom 17.12.2026: alle Zeilen aus alt (stufe3b.json,
    massen_alle_*.json, stufe3b_kombi.json) mit kraftlosem Oeffnen neu rechnen, alle anderen
    Zeilen unveraendert uebernehmen (Stichprobe von 3 Zeilen zur Bestaetigung neu gerechnet).
    Ergebnis in neu, gleiche Dateistruktur, je Zeile Feld "neu_gerechnet"."""
    import glob
    from multiprocessing import Pool
    os.makedirs(neu, exist_ok=True)
    with open(os.path.join(alt, "stufe3b.json"), encoding="utf-8") as fh:
        stufen = json.load(fh)
    massen = []
    for f in sorted(glob.glob(os.path.join(alt, "massen_alle_*.json"))):
        with open(f, encoding="utf-8") as fh:
            massen += json.load(fh)
    kombi_pfad = os.path.join(alt, "stufe3b_kombi.json")
    with open(kombi_pfad, encoding="utf-8") as fh:
        kombi = json.load(fh)

    alle_zeilen = []          # (Ort, tf, r)
    for name, zeilen in stufen.items():
        for tf, r in zeilen:
            alle_zeilen.append((("stufe3b", name), tf, r))
    for tf, r in massen:
        alle_zeilen.append((("massen_alle", None), tf, r))
    for name, zeilen in kombi.items():
        if name == "kombination":
            continue
        for tf, r in zeilen:
            alle_zeilen.append((("kombi", name), tf, r))

    def schluessel(r):
        return (r["masse"], r["mu"], r["objekt_x"], r["objekt_y"], r["folge"], r["oeffnen"],
                r["hub_m"], r.get("wegheben_m", 0.0), r["grenze"])

    zu_rechnen = {}
    for _, _, r in alle_zeilen:
        if r["oeffnen"] in KRAFTLOS:
            zu_rechnen[schluessel(r)] = r
    # Stichprobe ohne kraftlos: je eine Zeile aus Stufe B, Massenreihe und Stufe E
    stich = []
    for ort, tf, r in alle_zeilen:
        if r["oeffnen"] not in KRAFTLOS and (ort[1] in ("Stufe B", "Stufe E") or ort[0] == "massen_alle"):
            if not any(o == ort[0] + str(ort[1]) for o, _ in stich):
                stich.append((ort[0] + str(ort[1]), r))
        if len(stich) == 3:
            break
    print(f"Neu zu rechnen (kraftlos, verschiedene Bedingungen): {len(zu_rechnen)}; Stichprobe: {len(stich)}",
          flush=True)
    t0 = time.perf_counter()
    with Pool(prozesse) as pool:
        neu_r = pool.map(_lauf_aus_zeile, list(zu_rechnen.values()) + [r for _, r in stich])
    print(f"Gerechnet in {time.perf_counter() - t0:.0f} s", flush=True)
    neu_map = dict(zip(zu_rechnen.keys(), neu_r[:len(zu_rechnen)]))

    # Stichprobe: jedes Feld gleich?
    for (wo, r_alt), r_neu in zip(stich, neu_r[len(zu_rechnen):]):
        abw = [k for k in r_alt if k != "neu_gerechnet" and r_alt.get(k) != r_neu.get(k)]
        print(f"Stichprobe {wo}: {r_alt['masse']} kg {r_alt['folge']}/{r_alt['oeffnen']}"
              f" mu {r_alt['mu']} -> {'alle Felder gleich' if not abw else 'ABWEICHUNG ' + str(abw)}")

    def ersetzen(r):
        if r["oeffnen"] in KRAFTLOS:
            n = dict(neu_map[schluessel(r)])
            n["neu_gerechnet"] = True
            return n
        n = dict(r)
        n["neu_gerechnet"] = False
        return n

    stufen_neu = {name: [(tf, ersetzen(r)) for tf, r in zeilen] for name, zeilen in stufen.items()}
    massen_neu = [(tf, ersetzen(r)) for tf, r in massen]
    kombi_neu = {name: (wert if name == "kombination" else [(tf, ersetzen(r)) for tf, r in wert])
                 for name, wert in kombi.items()}
    for datei, inhalt in (("stufe3b.json", stufen_neu), ("massen_alle.json", massen_neu),
                          ("stufe3b_kombi.json", kombi_neu)):
        with open(os.path.join(neu, datei), "w", encoding="utf-8") as fh:
            json.dump(inhalt, fh, indent=1, ensure_ascii=False)

    # Ausgabe: alle Stufen wie bisher, Markierung neu/uebernommen
    for name, zeilen in stufen_neu.items():
        print(f"\n=== {name} ===")
        for tf, r in zeilen:
            print(f"{tf} | {'NEU' if r['neu_gerechnet'] else 'uebernommen'} | {_txt(r)}")
    print("\n=== Massenreihe alle 60 Kombinationen (nur neu gerechnete) ===")
    for tf, r in massen_neu:
        if r["neu_gerechnet"]:
            print(f"{tf} | NEU | {_txt(r)}")
    print("\n=== Stufen C-F fuer Variante B (stufe3b_kombi.json) ===")
    print("alle Zeilen uebernommen" if not any(r["neu_gerechnet"] for n, w in kombi_neu.items()
                                               if n != "kombination" for _, r in w) else "enthaelt NEU")

    # Rangfolge Stufe B (wie bisher) und "frei bis" ueber alle 60 Kombinationen
    b = [r for _, r in stufen_neu["Stufe B"]]
    kb = sorted(b, key=rang)
    print("\nReihung Stufe B (korrigiert, Kriterium wie bisher):")
    for i, r in enumerate(kb[:10]):
        print(f"  {i + 1}. ({r['objekt_x']}, {r['objekt_y']}) {r['folge']}/{r['oeffnen']}  bestanden {alles_ok(r)}"
              f"  Oeffnen-Verschub {r['oeffnen_verschub_mm']:.1f} mm  Ende {r['ende_kipp_grad']:.1f} Grad /"
              f" {r['ende_kontakte_hand']} / {r['ende_kraft_hand_N']:.1f} N")
    print(f"  bestanden: {sum(1 for r in b if alles_ok(r))} von {len(b)}")
    gruppen = {}
    for r in b + [r for _, r in massen_neu]:
        gruppen.setdefault((r["objekt_x"], r["objekt_y"], r["folge"], r["oeffnen"]), {})[r["masse"]] = r
    erg = []
    for k, d in gruppen.items():
        durch = 0.0
        for m_ in sorted(d):
            if d[m_]["absetzen_ok"]:
                durch = m_
            else:
                break
        erg.append((durch, max([m_ for m_ in d if d[m_]["absetzen_ok"]], default=0.0), k, d))
    erg.sort(key=lambda e: (-e[0], -e[1]))
    print("\nHand frei bis (durchgehend ab 0,5 kg) | hoechste freie Masse | Kombination | je Masse")
    for durch, mx, k, d in erg:
        print(f"  {durch:4.2f} | {mx:4.2f} | {k} | " + " ".join(
            f"{m_}:{'F' if d[m_]['absetzen_ok'] else str(d[m_]['ende_kontakte_hand']) + '/' + format(d[m_]['ende_kraft_hand_N'], '.1f') + '/' + format(d[m_]['ende_kipp_grad'], '.0f') + 'G'}"
            for m_ in sorted(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--schnittstelle", default="lo")
    ap.add_argument("--kp", type=float, default=2.0)
    ap.add_argument("--kd", type=float, default=0.1)
    ablauf_argumente(ap)
    ap.add_argument("--ohne_fenster", action="store_true", help="ein Lauf ohne Fenster und ohne DDS")
    ap.add_argument("--fenster", action="store_true",
                    help="ein Lauf wie --ohne_fenster, aber mit MuJoCo-Fenster")
    ap.add_argument("--kamera", choices=["oben", "seite", "frei"], default="oben",
                    help="nur --fenster: Kameraeinstellung")
    ap.add_argument("--zeitlupe", type=float, default=1.0,
                    help="nur --fenster: 0.25 = Simulation viermal langsamer als Echtzeit")
    ap.add_argument("--video", default=None, metavar="DATEI.mp4",
                    help="ein Lauf wie --ohne_fenster, dazu Video (offscreen)")
    ap.add_argument("--video_tempo", type=float, default=1.0,
                    help="nur --video: Wiedergabetempo, 0.5 = halbe Geschwindigkeit")
    ap.add_argument("--masse", type=float, default=0.5, help="nur --ohne_fenster")
    ap.add_argument("--reibung", type=float, default=0.6, help="nur --ohne_fenster")
    ap.add_argument("--momentgrenze", type=float, default=None, help="nur --ohne_fenster")
    ap.add_argument("--objekt_x", type=float, default=0.118, help="nur --ohne_fenster")
    ap.add_argument("--objekt_y", type=float, default=-0.054, help="nur --ohne_fenster")
    ap.add_argument("--verlauf", action="store_true", help="nur --ohne_fenster: Zeitverlauf ausgeben")
    ap.add_argument("--matrix", choices=["vorversuche", "haupt", "massen", "alle"], default=None)
    ap.add_argument("--matrix_folge", choices=["gestuft", "gleichzeitig"], default="gestuft",
                    help="Schliessfolge fuer die Testfaelle mit Heben")
    ap.add_argument("--json", default=None, help="Ergebnis der Matrix als JSON-Datei")
    ap.add_argument("--massen_alle", default=None, metavar="ORDNER",
                    help="Zusatz: Massen 0,5-1,25 kg fuer alle Kombinationen aus Stufe B")
    ap.add_argument("--teil", type=int, nargs=2, default=[0, 1], metavar=("I", "N"),
                    help="mit --massen_alle: Teil I von N")
    ap.add_argument("--kraftlos_nachrechnen", nargs=2, default=None, metavar=("ALT", "NEU"),
                    help="kraftlos-Zeilen aus ALT neu rechnen, Ergebnis nach NEU")
    ap.add_argument("--kombi_datei", default="stufe3b_kombi.json",
                    help="mit --stufen_kombi: Name der Ergebnisdatei")
    ap.add_argument("--stufen_kombi", default=None, metavar="ORDNER",
                    help="Stufen C-F fuer eine Kombination: --objekt_x/--objekt_y, --folge, --oeffnen")
    ap.add_argument("--matrix_absetzen", default=None, metavar="ORDNER",
                    help="Nachtest Absetzen (Stufen A bis F), Ergebnis-JSON in ORDNER")
    args = ap.parse_args()

    if args.schnittstelle != "lo":
        print("Abbruch: Das Testprogramm läuft nur über 'lo'.")
        sys.exit(1)

    if args.kraftlos_nachrechnen:
        kraftlos_nachrechnen(*args.kraftlos_nachrechnen)
    elif args.stufen_kombi:
        stufen_kombi(args.stufen_kombi, (args.objekt_x, args.objekt_y), args.folge, args.oeffnen,
                     args.kombi_datei)
    elif args.massen_alle:
        massen_alle(args.massen_alle, args.teil[0], args.teil[1])
    elif args.matrix_absetzen:
        matrix_absetzen(args.matrix_absetzen)
    elif args.matrix:
        matrix(args.matrix, args.matrix_folge, args.json)
    elif args.ohne_fenster or args.fenster or args.video:
        if args.fenster and args.video:
            print("Bitte --fenster und --video getrennt aufrufen.")
            sys.exit(1)
        if args.zeitlupe <= 0 or args.video_tempo <= 0:
            print("--zeitlupe und --video_tempo muessen groesser als 0 sein.")
            sys.exit(1)
        if args.video and not all(c.isalnum() or c in "._-" for c in os.path.basename(args.video)):
            print("Dateiname nur mit Buchstaben, Ziffern und . _ -")
            sys.exit(1)
        beob = None
        if args.fenster:
            beob = Fenster(args.kamera, args.zeitlupe)
        elif args.video:
            beob = Video(args.video, args.video_tempo)
        roh = lauf_ohne_fenster(
            masse=args.masse, reibung=args.reibung, folge=args.folge, grenze=args.momentgrenze,
            hub=args.hub, kp=args.kp, kd=args.kd, pause=args.pause, hubzeit=args.hubzeit,
            haltezeit=args.haltezeit, schliesszeit=args.schliesszeit, verlauf=args.verlauf,
            objekt_x=args.objekt_x, objekt_y=args.objekt_y, oeffnen=args.oeffnen,
            oeffnen_pause=args.oeffnen_pause, wegheben=args.wegheben, beobachter=beob)
        if roh is None:
            print("Lauf abgebrochen (Fenster geschlossen).")
            return
        r = bewerten(roh)
        verlauf = r.pop("verlauf", None)
        if verlauf:
            print("t s | Phase | rel_z mm | Kipp | Kontakte Hand | Fn N | Kontakte Tisch | Hub mm")
            for v in verlauf:
                print(" | ".join(str(x) for x in v))
        for k, v in r.items():
            print(f"  {k}: {v}")
        if args.fenster:
            beob.offen_halten()
    else:
        live(args)


if __name__ == "__main__":
    main()
