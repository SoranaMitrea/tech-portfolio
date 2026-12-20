#!/usr/bin/env python3
# g1_dex3_stufe3c.py
#
# Messreihe Stufe 3c (nur Simulation, ohne Fenster, ohne Netzverkehr): Kraefte je Fingerglied,
# Abstaende beim Oeffnen und Varianten des Daumens beim Oeffnen.
#
# Nutzt unveraendert: Szene (g1_dex3_szene: szene_bauen, ablauf, q_soll, festhalten, messen),
# Bruecke (Klasse Hand: befehl_empfangen -> steuern) und Auswertung (g1_dex3_test_szene:
# befehl_fuellen, auswerten, bewerten). Bestehende Dateien werden nicht geaendert.
#
# Eingriff nur beim Oeffnen des Daumens, ab Beginn der Phase, in der der Daumen oeffnet
# ("Oeffnen" bzw. "OeffnenDaumen"), bis zum Laufende:
#   --ziel_t1 GRAD  Zielwinkel thumb_1 "offen" statt 0. Oeffnungsrichtung ist negativ
#                   (Schliessen ist positiv), erlaubt bis -41,5 Grad (Gelenkgrenze).
#                   Die Rampe fuehrt von "zu" auf diesen Wert, danach bleibt er.
#   --tau_t1 NM     konstantes Zusatzmoment auf thumb_1 in Oeffnungsrichtung (gesendet: -tau),
#                   zusaetzlich zum PD-Regler. Die Bruecke begrenzt die Summe auf die Momentgrenze.
#   --kp_daumen KP  kp von thumb_0/1/2 beim Oeffnen (Nebenreihe C). kd bleibt 0,1.
#
# Reihen (alle 0,49 Nm, mu 0,6, Hub 0,20 m, Halten 5 s, ohne Wegheben):
#   A  Normalkraft je Fingerglied ueber der Zeit, Abstand Zylinder - thumb_1 und
#      Zylinder - Daumenstellung "offen", Verschub beim Oeffnen
#   B  Zielwinkel thumb_1 (0, -5, -10, -20, -30, -40 Grad) und tau (0 ... 0,49 Nm)
#   C  kp 2, 5, 10, 20 je mit zwei Zielwinkeln aus B (Wirkung in der Simulation,
#      Machbarkeit an der echten Hand offen)
#
# Aufruf:
#   source ~/venv_sim/bin/activate
#   unset CYCLONEDDS_URI
#   python g1_dex3_stufe3c.py --reihe alle --ordner ergebnisse/stufe3c
#   python g1_dex3_stufe3c.py --einzel --variante B --masse 1.5 --ziel_t1 -20

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import g1_dex3_szene as szene
import g1_dex3_test_szene as ts
from g1_dex3_szene import N, ZU, ablauf, q_soll
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

mj = szene.mujoco

VARIANTEN = {
    "Referenz": dict(objekt_x=0.118, objekt_y=-0.054, folge="gestuft", oeffnen="gleichzeitig"),
    "B": dict(objekt_x=0.115, objekt_y=-0.060, folge="daumen_zuerst", oeffnen="daumen_zuerst"),
}
MASSEN = (1.0, 1.5)
GRENZE = 0.49
MU = 0.6
HUB = 0.20
T1_GRENZE_GRAD = -41.5          # Gelenkgrenze thumb_1 (-0,724312 rad)
DAUMEN_AUF_START = ("Oeffnen", "OeffnenDaumen")
GLIEDER = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1", "palm")
PHASENGRUPPE = {
    "Finger": "Schliessen", "Pause": "Schliessen", "Daumen": "Schliessen", "Schliessen": "Schliessen",
    "Anziehen": "Schliessen", "Oben": "Halten", "Senken": "Absetzen", "Absetzen": "Absetzen",
    "Oeffnen": "Oeffnen", "OeffnenDaumen": "Oeffnen", "OeffnenPause": "Oeffnen",
    "OeffnenFinger": "Oeffnen", "Ruhe": "Oeffnen",
}

_dds = False


def _glied(model, g):
    b = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
    if b == "left_wrist_yaw_link":
        return "palm"
    return b.replace("left_hand_", "").replace("_link", "")


def lauf(variante, masse, ziel_t1_grad=0.0, tau_t1=0.0, kp_daumen=None, verlauf=False):
    """Ein Ablauf UC-01 mit Eingriff beim Oeffnen des Daumens. Gibt ein dict zurueck."""
    global _dds
    if not _dds:
        ChannelFactoryInitialize(ts.DOMAIN_OHNE_FENSTER, "lo")
        _dds = True
    if not (T1_GRENZE_GRAD <= ziel_t1_grad <= 0.0):
        raise ValueError("Zielwinkel thumb_1 ausserhalb 0 ... -41,5 Grad")
    v = VARIANTEN[variante]
    liste = ["--masse", str(masse), "--reibung", str(MU), "--folge", v["folge"],
             "--hub", str(HUB), "--haltezeit", "5", "--objekt_x", str(v["objekt_x"]),
             "--objekt_y", str(v["objekt_y"]), "--oeffnen", v["oeffnen"],
             "--momentgrenze", str(GRENZE)]
    sargs = szene.argumente(liste)
    sz = szene.szene_bauen(sargs)
    model, data = sz.model, sz.data
    hand = szene.Hand(model, "left")          # Klasse der Bruecke, unveraendert
    cmd = unitree_hg_msg_dds__HandCmd_()
    ziel_t1 = math.radians(ziel_t1_grad)

    # Kollisionsteile der Hand nach Glied, thumb_1 (Quader) fuer den Abstand
    glied_von = {g: _glied(model, g) for g in sz.hand_geoms}
    g_t1 = next(g for g, n in glied_von.items() if n == "thumb_1")

    # Daumenstellung "offen" (alle Winkel 0, wie zu Beginn): Punkte im thumb_1-Quader,
    # im Handgelenk-System gespeichert. Der Abstand zum Zylinder wird spaeter mit der
    # aktuellen Lage des Handgelenks gerechnet.
    mj.mj_forward(model, data)
    R0 = data.xmat[sz.wid].reshape(3, 3).copy()
    p0 = data.xpos[sz.wid].copy()
    gs = model.geom_size[g_t1]
    gr = data.geom_xmat[g_t1].reshape(3, 3)
    raster = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]) * gs
    welt = raster @ gr.T + data.geom_xpos[g_t1]
    offen_hand = (welt - p0) @ R0            # im Handgelenk-System
    radius, halbh = szene.RADIUS, szene.HALBHOEHE

    def abstand_offen():
        R = data.xmat[sz.wid].reshape(3, 3)
        pts = offen_hand @ R.T + data.xpos[sz.wid]
        Ro = np.zeros(9)
        mj.mju_quat2Mat(Ro, data.qpos[sz.oadr + 3:sz.oadr + 7])
        achse = Ro.reshape(3, 3)[:, 2]
        d = pts - data.qpos[sz.oadr:sz.oadr + 3]
        axial = d @ achse
        radial = np.linalg.norm(d - np.outer(axial, achse), axis=1)
        innen = np.abs(axial) <= halbh
        werte = np.where(innen, radial - radius, np.hypot(np.maximum(radial - radius, 0),
                                                         np.abs(axial) - halbh))
        return float(werte.min())

    fromto = np.zeros(6)
    f6 = np.zeros(6)
    tau_max = np.zeros(N)
    proben, reihe = [], []
    naechster = 0.0
    schritt = 0
    m0 = szene.messen(sz)
    z0, start_xy = m0.pos[2], m0.pos[:2].copy()
    abstand_start = min(mj.mj_geomDistance(model, data, int(g), sz.og, 0.05, fromto)
                        for g in sz.hand_geoms)
    daumen_auf = False
    pos_auf = None
    q1_adr = hand.qpos_adr[1]

    while True:
        if data.time >= naechster - 1e-9:
            a = ablauf(data.time, sargs)
            if a.ende:
                break
            if a.phase in DAUMEN_AUF_START:
                daumen_auf = True
            ts.befehl_fuellen(cmd, q_soll(a), 2.0, 0.1, False, a.daumen_kraftlos)
            if daumen_auf:
                c1 = cmd.motor_cmd[1]
                c1.q = ZU[1] * a.s_daumen + ziel_t1 * (1.0 - a.s_daumen)
                c1.tau = -tau_t1
                if kp_daumen is not None:
                    for i in (0, 1, 2):
                        cmd.motor_cmd[i].kp = kp_daumen
            hand.befehl_empfangen(cmd)
            naechster += ts.TAKT
        hand.steuern(data)
        mj.mj_step(model, data)
        a = ablauf(data.time, sargs)
        szene.festhalten(data, sz, a.hub, a.v_hub)
        np.maximum(tau_max, np.abs(data.actuator_force[hand.aktor_id]), out=tau_max)
        schritt += 1
        if schritt % 5 == 0:
            m = szene.messen(sz)
            m.q_thumb1 = float(data.qpos[q1_adr])
            proben.append((data.time, a.phase, m, a.hub))
            # Normalkraft je Glied
            fn = dict.fromkeys(GLIEDER, 0.0)
            for k in range(data.ncon):
                c = data.contact[k]
                if c.geom1 == sz.og:
                    o = c.geom2
                elif c.geom2 == sz.og:
                    o = c.geom1
                else:
                    continue
                if o in glied_von:
                    mj.mj_contactForce(model, data, k, f6)
                    fn[glied_von[o]] += f6[0]
            if a.phase in PHASENGRUPPE and PHASENGRUPPE[a.phase] == "Oeffnen" and pos_auf is None:
                pos_auf = m.pos[:2].copy()
            verschub = float(np.linalg.norm(m.pos[:2] - pos_auf) * 1000) if pos_auf is not None else 0.0
            reihe.append(dict(
                t=round(data.time, 3), phase=a.phase, fn={k_: round(v_, 3) for k_, v_ in fn.items()},
                abst_t1_mm=round(mj.mj_geomDistance(model, data, int(g_t1), sz.og, 0.2, fromto) * 1000, 2),
                abst_offen_mm=round(abstand_offen() * 1000, 2), verschub_mm=round(verschub, 2),
                q_t1_grad=round(math.degrees(data.qpos[q1_adr]), 2),
                m_t1_Nm=round(float(data.actuator_force[hand.aktor_id[1]]), 4),
                kipp=round(m.kipp, 2), n_hand=m.n_hand))

    r = ts.auswerten(proben, sz, masse, HUB, tau_max, hand, z0, start_xy, False)
    # wie in g1_dex3_test_szene.lauf_ohne_fenster
    r["abstand_start_mm"] = float(abstand_start * 1000)
    r.update(objekt_x=v["objekt_x"], objekt_y=v["objekt_y"], oeffnen=v["oeffnen"], wegheben_m=0.0)
    r.update(mu=MU, folge=v["folge"], grenze="0,49")
    r = ts.bewerten(r)
    ende = reihe[-1]
    r.update(variante=variante, ziel_t1_grad=ziel_t1_grad, tau_t1_Nm=tau_t1,
             kp_daumen=2.0 if kp_daumen is None else kp_daumen, mu=MU, grenze="0,49",
             ende_fn_t1_N=ende["fn"]["thumb_1"], ende_fn_glieder=ende["fn"],
             ende_abst_t1_mm=ende["abst_t1_mm"], ende_abst_offen_mm=ende["abst_offen_mm"],
             ende_m_t1_Nm=ende["m_t1_Nm"])
    # Kenngroessen je Phasengruppe (Normalkraft je Glied: Mittel und Hoechstwert)
    gruppen = {}
    for e in reihe:
        g = PHASENGRUPPE.get(e["phase"])
        if g:
            gruppen.setdefault(g, []).append(e)
    r["fn_phasen"] = {g: {gl: {"mittel": round(float(np.mean([e["fn"][gl] for e in es])), 3),
                               "max": round(float(np.max([e["fn"][gl] for e in es])), 3),
                               "ende": round(es[-1]["fn"][gl], 3)} for gl in GLIEDER}
                      for g, es in gruppen.items()}
    auf = gruppen.get("Oeffnen", [])
    if auf:
        r["oeffnen_abst_t1_min_mm"] = min(e["abst_t1_mm"] for e in auf)
        r["oeffnen_abst_offen_anfang_mm"] = auf[0]["abst_offen_mm"]
        r["oeffnen_abst_offen_min_mm"] = min(e["abst_offen_mm"] for e in auf)
        r["oeffnen_verschub_ende_mm"] = auf[-1]["verschub_mm"]
    if verlauf:
        r["verlauf"] = reihe
    return r


def _lauf_kw(kw):
    return lauf(**kw)


# ---------------------------------------------------------------------------
# Tabellen
# ---------------------------------------------------------------------------

def zeile_b(r):
    frei = "ja" if r["absetzen_ok"] else "NEIN"
    return (f"{r['variante']:8s} | {r['masse']:.1f} kg | Ziel t1 {r['ziel_t1_grad']:+6.1f} Grad | "
            f"tau {r['tau_t1_Nm']:.2f} Nm | kp {r['kp_daumen']:4.1f} | folgt {'ja' if r.get('folgt') else 'NEIN'} | "
            f"Absinken {r['halten_absinken_mm']:+.2f} mm | Verschub Oeffnen {r['oeffnen_verschub_mm']:.1f} mm | "
            f"Ende: Kipp {r['ende_kipp_grad']:.1f} Grad, Kontakte {r['ende_kontakte_hand']}, "
            f"Fn thumb_1 {r['ende_fn_t1_N']:.2f} N, Fn Hand {r['ende_kraft_hand_N']:.2f} N, "
            f"thumb_1 {r['ende_thumb1_grad']:+.1f} Grad, M thumb_1 {r['ende_m_t1_Nm']:+.3f} Nm, "
            f"Abstand t1 {r['ende_abst_t1_mm']:.1f} mm, Abstand 'offen' {r['ende_abst_offen_mm']:.1f} mm | frei {frei}")


def tabelle_a(r):
    z = [f"--- {r['variante']}, {r['masse']} kg: Normalkraft je Glied in N (Mittel / Max / Ende der Phase)"]
    z.append("Phase      | " + " | ".join(f"{g:>17s}" for g in GLIEDER))
    for ph in ("Schliessen", "Halten", "Absetzen", "Oeffnen"):
        w = r["fn_phasen"].get(ph)
        if w:
            z.append(f"{ph:10s} | " + " | ".join(
                f"{w[g]['mittel']:5.1f}/{w[g]['max']:5.1f}/{w[g]['ende']:5.1f}" for g in GLIEDER))
    z.append(f"Oeffnen: Abstand Zylinder-thumb_1 min {r['oeffnen_abst_t1_min_mm']:.1f} mm, Ende "
             f"{r['ende_abst_t1_mm']:.1f} mm | Abstand Zylinder-Daumenstellung 'offen' Anfang "
             f"{r['oeffnen_abst_offen_anfang_mm']:.1f} mm, min {r['oeffnen_abst_offen_min_mm']:.1f} mm, "
             f"Ende {r['ende_abst_offen_mm']:.1f} mm (negativ = Zylinder ragt hinein) | Verschub Ende "
             f"{r['oeffnen_verschub_ende_mm']:.1f} mm | frei {'ja' if r['absetzen_ok'] else 'NEIN'}")
    # Verlauf beim Oeffnen in 0,25-s-Schritten
    auf = [e for e in r["verlauf"] if PHASENGRUPPE.get(e["phase"]) == "Oeffnen"]
    t0 = auf[0]["t"]
    z.append("  t ab Oeffnen | Phase | thumb_1 Grad | M thumb_1 Nm | Abst t1 mm | Abst offen mm | Verschub mm "
             "| Fn t0/t1/t2 N | Fn i0/i1/m0/m1/palm N | Kipp | Kontakte")
    for e in auf:
        if abs(((e["t"] - t0) / 0.25) - round((e["t"] - t0) / 0.25)) < 0.021:
            f = e["fn"]
            z.append(f"  {e['t'] - t0:5.2f} | {e['phase']:13s} | {e['q_t1_grad']:+6.1f} | {e['m_t1_Nm']:+.3f} | "
                     f"{e['abst_t1_mm']:6.1f} | {e['abst_offen_mm']:6.1f} | {e['verschub_mm']:5.1f} | "
                     f"{f['thumb_0']:.1f}/{f['thumb_1']:.1f}/{f['thumb_2']:.1f} | "
                     f"{f['index_0']:.1f}/{f['index_1']:.1f}/{f['middle_0']:.1f}/{f['middle_1']:.1f}/{f['palm']:.1f} | "
                     f"{e['kipp']:.1f} | {e['n_hand']}")
    return "\n".join(z)


def _schreiben(ordner, name, daten, text):
    with open(os.path.join(ordner, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(daten, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(ordner, f"{name}.log"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text, flush=True)


def reihen(ordner, welche, prozesse=4):
    os.makedirs(ordner, exist_ok=True)
    kombis = [(v, m) for v in VARIANTEN for m in MASSEN]

    if welche in ("A", "alle"):
        auftraege = [dict(variante=v, masse=m, verlauf=True) for v, m in kombis]
        with Pool(prozesse) as p:
            erg = p.map(_lauf_kw, auftraege)
        text = "=== Reihe A: Kraefte und Abstaende (Standardoeffnung, Ziel thumb_1 0 Grad, tau 0, kp 2) ===\n"
        text += "\n\n".join(tabelle_a(r) for r in erg)
        _schreiben(ordner, "reihe_a", erg, text)

    ziele = (0.0, -5.0, -10.0, -20.0, -30.0, -40.0)
    taus = (0.0, 0.1, 0.2, 0.3, 0.49)
    if welche in ("B", "alle"):
        auftraege = ([dict(variante=v, masse=m, ziel_t1_grad=z) for v, m in kombis for z in ziele]
                     + [dict(variante=v, masse=m, tau_t1=t) for v, m in kombis for t in taus])
        with Pool(prozesse) as p:
            erg = p.map(_lauf_kw, auftraege)
        n_z = len(kombis) * len(ziele)
        text = "=== Reihe B1: Zielwinkel thumb_1 beim Oeffnen (tau 0, kp 2) ===\n"
        text += "\n".join(zeile_b(r) for r in erg[:n_z])
        text += "\n\n=== Reihe B2: konstantes tau auf thumb_1 in Oeffnungsrichtung (Ziel 0, kp 2) ===\n"
        text += "\n".join(zeile_b(r) for r in erg[n_z:])
        # Bester Zielwinkel: meiste freie Laeufe, bei Gleichstand der kleinere Betrag
        frei_je_ziel = {z: sum(1 for r in erg[:n_z] if r["ziel_t1_grad"] == z and r["absetzen_ok"])
                        for z in ziele}
        bester = sorted(ziele, key=lambda z: (-frei_je_ziel[z], abs(z)))[0]
        text += ("\n\nFrei je Zielwinkel (von 4 Laeufen): "
                 + ", ".join(f"{z:+.0f} Grad: {n}" for z, n in frei_je_ziel.items())
                 + f"\nBester Zielwinkel fuer Reihe C: {bester:+.0f} Grad")
        _schreiben(ordner, "reihe_b", {"zielwinkel": erg[:n_z], "tau": erg[n_z:],
                                       "frei_je_ziel": frei_je_ziel, "bester_ziel": bester}, text)
    if welche in ("C", "alle"):
        with open(os.path.join(ordner, "reihe_b.json"), encoding="utf-8") as fh:
            bester = json.load(fh)["bester_ziel"]
        zwei = (0.0, bester) if bester != 0.0 else (0.0, -20.0)
        auftraege = [dict(variante=v, masse=m, ziel_t1_grad=z, kp_daumen=k)
                     for v, m in kombis for z in zwei for k in (2.0, 5.0, 10.0, 20.0)]
        with Pool(prozesse) as p:
            erg = p.map(_lauf_kw, auftraege)
        text = ("=== Reihe C (Nebenreihe): kp von thumb_0/1/2 beim Oeffnen, Zielwinkel "
                f"{zwei[0]:+.0f} und {zwei[1]:+.0f} Grad ===\n"
                "Wirkung in der Simulation, Machbarkeit an der echten Hand offen.\n")
        text += "\n".join(zeile_b(r) for r in erg)
        _schreiben(ordner, "reihe_c", erg, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reihe", choices=["A", "B", "C", "alle"], default=None)
    ap.add_argument("--ordner", default="ergebnisse/stufe3c")
    ap.add_argument("--einzel", action="store_true", help="ein Lauf, Ergebnis ausgeben")
    ap.add_argument("--variante", choices=list(VARIANTEN), default="B")
    ap.add_argument("--masse", type=float, default=1.5)
    ap.add_argument("--ziel_t1", type=float, default=0.0, help="Grad, 0 bis -41,5")
    ap.add_argument("--tau_t1", type=float, default=0.0, help="Nm in Oeffnungsrichtung")
    ap.add_argument("--kp_daumen", type=float, default=None)
    ap.add_argument("--schnittstelle", default="lo")
    args = ap.parse_args()
    if args.schnittstelle != "lo":
        print("Abbruch: nur ueber 'lo'.")
        sys.exit(1)
    if args.reihe:
        t0 = time.perf_counter()
        reihen(args.ordner, args.reihe)
        print(f"\nDauer {time.perf_counter() - t0:.0f} s")
    elif args.einzel:
        r = lauf(args.variante, args.masse, args.ziel_t1, args.tau_t1, args.kp_daumen)
        print(zeile_b(r))
        for k, v in r.items():
            if k != "fn_phasen":
                print(f"  {k}: {v}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
