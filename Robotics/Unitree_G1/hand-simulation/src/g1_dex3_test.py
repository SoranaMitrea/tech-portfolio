#!/usr/bin/env python3
# g1_dex3_test.py
#
# Kleines Testprogramm fuer die Bruecke g1_dex3_bruecke.py.
# Es sendet HandCmd_ an eine Hand und liest HandState_ zurueck.
#
# Ablauf:
#   1. Mitte   3 s   alle 7 Gelenke fahren in die Mitte ihres Bereichs
#   2. Sinus   8 s   jedes Gelenk faehrt langsam zwischen seinen Grenzen hin und her
#   3. Stop    2 s   timeout-Bit gesetzt, kp = kd = 0: kein Moment mehr
#
# Aufruf (zweites Terminal, Bruecke laeuft schon):
#   source ~/venv_sim/bin/activate
#   unset CYCLONEDDS_URI
#   python g1_dex3_test.py L        (linke Hand)
#   python g1_dex3_test.py R        (rechte Hand)

import argparse
import math
import sys
import threading
import time

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

FINGER = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
N = 7

# Gelenkgrenzen in rad aus g1_29dof_with_hand.xml, Reihenfolge Motor 0 bis 6
GRENZEN = {
    "left": [
        (-1.0472, 1.0472),
        (-0.724312, 1.0472),
        (0.0, 1.74533),
        (-1.5708, 0.0),
        (-1.74533, 0.0),
        (-1.5708, 0.0),
        (-1.74533, 0.0),
    ],
    "right": [
        (-1.0472, 1.0472),
        (-1.0472, 0.724312),
        (-1.74533, 0.0),
        (0.0, 1.5708),
        (0.0, 1.74533),
        (0.0, 1.5708),
        (0.0, 1.74533),
    ],
}

PHASEN = [("Mitte", 3.0), ("Sinus", 8.0), ("Stop", 2.0)]
TAKT = 0.01  # 100 Hz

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hand", choices=["L", "R"])
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--schnittstelle", default="lo")
    args = ap.parse_args()

    if args.schnittstelle != "lo":
        print("Abbruch: Das Testprogramm läuft nur über 'lo'.")
        sys.exit(1)

    seite = "left" if args.hand == "L" else "right"
    grenzen = GRENZEN[seite]

    ChannelFactoryInitialize(args.domain, args.schnittstelle)

    pub = ChannelPublisher(f"rt/dex3/{seite}/cmd", HandCmd_)
    pub.Init()
    sub = ChannelSubscriber(f"rt/lf/dex3/{seite}/state", HandState_)
    sub.Init(zustand_empfangen, 0)

    cmd = unitree_hg_msg_dds__HandCmd_()

    print(f"Teste {seite}e Hand. Abbruch mit Strg+C.")
    t_start = time.perf_counter()
    letzte_ausgabe = -1.0
    phase_alt = None

    try:
        while True:
            t = time.perf_counter() - t_start

            # Phase bestimmen
            rest = t
            phase = None
            t_phase = 0.0
            for name, dauer in PHASEN:
                if rest < dauer:
                    phase = name
                    t_phase = rest
                    break
                rest -= dauer
            if phase is None:
                break

            if phase != phase_alt:
                print(f"\n--- Phase: {phase} ---")
                phase_alt = phase

            q_soll = [0.0] * N
            for i in range(N):
                lo, hi = grenzen[i]
                mitte = 0.5 * (lo + hi)
                amplitude = 0.5 * (hi - lo)
                c = cmd.motor_cmd[i]
                if phase == "Mitte":
                    q_soll[i] = mitte
                    c.mode = mode_byte(i, False)
                    c.q = mitte
                    c.dq = 0.0
                    c.tau = 0.0
                    c.kp = 1.5
                    c.kd = 0.1
                elif phase == "Sinus":
                    q_soll[i] = mitte + amplitude * math.sin(2.0 * math.pi * t_phase / 4.0)
                    c.mode = mode_byte(i, False)
                    c.q = q_soll[i]
                    c.dq = 0.0
                    c.tau = 0.0
                    c.kp = 1.5
                    c.kd = 0.1
                else:  # Stop
                    q_soll[i] = 0.0
                    c.mode = mode_byte(i, True)
                    c.q = 0.0
                    c.dq = 0.0
                    c.tau = 0.0
                    c.kp = 0.0
                    c.kd = 0.0

            pub.Write(cmd)

            # alle 0,5 s: Soll und Ist ausgeben
            if t - letzte_ausgabe >= 0.5:
                letzte_ausgabe = t
                with zustand_lock:
                    z = letzter_zustand
                    n_z = anzahl_zustaende
                if z is None:
                    print(f"t = {t:5.1f} s   noch kein Zustand empfangen (läuft die Brücke?)")
                else:
                    zeile = []
                    for i in range(N):
                        ist = z.motor_state[i].q
                        zeile.append(f"{i}: {math.degrees(q_soll[i]):6.1f} -> {math.degrees(ist):6.1f}")
                    print(f"t = {t:5.1f} s   Soll -> Ist in Grad   " + "   ".join(zeile))

            time.sleep(TAKT)
    except KeyboardInterrupt:
        pass
    finally:
        # zum Schluss kein Moment mehr
        for i in range(N):
            c = cmd.motor_cmd[i]
            c.mode = mode_byte(i, True)
            c.q = 0.0
            c.dq = 0.0
            c.tau = 0.0
            c.kp = 0.0
            c.kd = 0.0
        pub.Write(cmd)
        time.sleep(0.2)
        with zustand_lock:
            n_z = anzahl_zustaende
        print(f"\nFertig. Zustandsnachrichten empfangen: {n_z}")


if __name__ == "__main__":
    main()
