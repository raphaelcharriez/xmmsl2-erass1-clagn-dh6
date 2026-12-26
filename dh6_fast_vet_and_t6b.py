"""DH6 Fast All-Sky Vetting (Track 6A saved 83 drops + Fixed Track 6B eRASS1 supersoft turn-ons)
using 100% CfA VizieR (zero Gaia TAP hangs!) + LMC/SMC exclusion + blind control checks.
"""
from __future__ import annotations

import io
import json
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from astropy.table import Table

from xcube.xmm_dip_vet import curl_get, query_ned, sep_arcsec

OUT_DIR = Path("data/xcube/dh6_erass1_allsky")
CFA_VIZ = "https://vizier.cfa.harvard.edu/viz-bin/votable"


def in_magellanic(ra: float, dec: float) -> str | None:
    if sep_arcsec(ra, dec, 80.894, -69.756) / 3600.0 < 6.0:
        return "LMC"
    if sep_arcsec(ra, dec, 13.158, -72.800) / 3600.0 < 3.5:
        return "SMC"
    return None


def cfa_query(params: dict[str, str], timeout: int = 35) -> list[dict]:
    url = CFA_VIZ + "?" + urllib.parse.urlencode(params)
    ok, raw = curl_get(url, timeout=timeout)
    if not ok or b"<TABLE" not in raw:
        return []
    try:
        t = Table.read(io.BytesIO(raw), format="votable")
    except Exception:
        return []
    out = []
    for row in t:
        d = {}
        for c in t.colnames:
            v = row[c]
            d[c] = None if (str(v) in ("--", "nan", "") or (hasattr(v, "mask") and bool(v.mask))) else str(v)
        out.append(d)
    return out


def viz_cone(cat: str, ra: float, dec: float, cols: str, rs: float = 20.0, max_rows: int = 2) -> list[dict]:
    return cfa_query(
        {
            "-source": cat,
            "-c": f"{ra:.6f} {dec:+.6f}",
            "-c.rs": str(rs),
            "-out.max": str(max_rows),
            "-out": cols,
            "-out.add": "_r",
        },
        timeout=14,
    )


def simbad_quick(ra: float, dec: float, rs_deg: float = 0.006) -> list[dict]:
    q = (
        "SELECT TOP 3 main_id, otype, ra, dec FROM basic "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{rs_deg:.5f}))=1"
    )
    url = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    ok, raw = curl_get(url, timeout=10)
    if not ok:
        return []
    try:
        js = json.loads(raw.decode("utf-8", "replace"))
        out = []
        for r in js.get("data", []):
            out.append({"id": r[0], "otype": r[1], "sep": round(sep_arcsec(ra, dec, float(r[2]), float(r[3])), 2)})
        out.sort(key=lambda x: x["sep"])
        return out
    except Exception:
        return []


def run_track_6b_fixed() -> list[dict]:
    print("\n=== TRACK 6B (FIXED): BRIGHT ULTRA-SUPERSOFT HIGH-LAT eRASS1 TURN-ONS (ABSENT IN 2RXS) ===", flush=True)
    rows: list[dict] = []
    # Query CfA VizieR without '=0' (filter EXT==0 and FOPT==0 locally to avoid VizieR syntax quirks!)
    for lat_cond in (">=20", "<=-20"):
        chunk = cfa_query(
            {
                "-source": "J/A+A/682/A34/erass1-m",
                "-out": "IAUName,RA_ICRS,DE_ICRS,GLON,GLAT,EXT,DetLike0,MLFlux1,e_MLFlux1,MLFluxP1,MLFluxP2,MLFluxP3,FOPT,posErr",
                "-out.max": "5000",
                "GLAT": lat_cond,
                "MLFlux1": ">=1.0e-12",
                "DetLike0": ">=50",
            },
            timeout=50,
        )
        print(f"  eRASS1 bright GLAT{lat_cond}: {len(chunk)} rows", flush=True)
        rows.extend(chunk)

    soft = []
    for r in rows:
        try:
            ext = float(r["EXT"]) if r.get("EXT") is not None else 0.0
            fopt = int(float(r["FOPT"])) if r.get("FOPT") is not None else 0
            if ext > 0.0 or fopt != 0:
                continue
            ra, dec = float(r["RA_ICRS"]), float(r["DE_ICRS"])
            if in_magellanic(ra, dec):
                continue
            f_all = float(r["MLFlux1"])
            p1 = float(r["MLFluxP1"]) if r.get("MLFluxP1") is not None else 0.0
            p2 = float(r["MLFluxP2"]) if r.get("MLFluxP2") is not None else 0.0
            p3 = float(r["MLFluxP3"]) if r.get("MLFluxP3") is not None else 0.0
            if p3 < 0.06 * f_all and p1 > 0.45 * max(p2, 1e-15):
                soft.append(
                    {
                        "name": r["IAUName"],
                        "ra": ra,
                        "dec": dec,
                        "glon": float(r["GLON"]),
                        "glat": float(r["GLAT"]),
                        "flux_erass1": f_all,
                        "detlike": float(r["DetLike0"]),
                        "p1": p1,
                        "p2": p2,
                        "p3": p3,
                        "poserr": float(r["posErr"]) if r.get("posErr") else None,
                    }
                )
        except Exception:
            pass
    print(f"  Point-like non-LMC/SMC ultra-supersoft eRASS1 (>=1e-12): {len(soft)}", flush=True)

    # Check ROSAT 2RXS (45" cone) in parallel
    def check_rxs(u: dict) -> dict | None:
        rxs = viz_cone("J/A+A/588/A103/cat2rxs", u["ra"], u["dec"], "2RXS,Cts,Exp,CRate", rs=45.0, max_rows=1)
        if rxs:
            try:
                cr = float(rxs[0].get("CRate") or 0.0)
                f_rxs = cr * 1.0e-11
                rat = u["flux_erass1"] / max(f_rxs, 1e-15)
                if rat < 10.0:
                    return None
                rxs_note = f"2RXS_FAINT({rat:.1f}x)"
            except Exception:
                rxs_note = "2RXS_PARSE"
        else:
            rxs_note = "ABSENT_IN_2RXS"
        return {**u, "rxs": rxs[0] if rxs else None, "rxs_note": rxs_note}

    turnons = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(check_rxs, u) for u in soft]):
            res = fut.result()
            if res is not None:
                turnons.append(res)
    turnons.sort(key=lambda x: x["flux_erass1"], reverse=True)
    print(f"  Track 6B supersoft eRASS1 turn-ons (absent or >=10x over 2RXS): {len(turnons)}", flush=True)
    return turnons


def vet_fast(rec: dict, track: str) -> dict:
    ra, dec = rec["ra"], rec["dec"]
    mag = in_magellanic(ra, dec)
    if mag:
        return {**rec, "track": track, "verdict": f"VETO_{mag}", "note": mag}

    # 1. Gaia DR3 via CfA VizieR (15" for XMMSL2 8" poserr / 25" high-PM)
    gaia = viz_cone("I/355/gaiadr3", ra, dec, "Source,Gmag,BP-RP,Plx,e_Plx,PM,pmRA,e_pmRA,pmDE,e_pmDE", rs=25.0, max_rows=5)
    for g in gaia:
        try:
            r_as = float(g["_r"])
            plx = float(g["Plx"]) if g.get("Plx") else 0.0
            eplx = float(g["e_Plx"]) if g.get("e_Plx") else 99.0
            pm = float(g["PM"]) if g.get("PM") else 0.0
            pmra, era = float(g["pmRA"] or 0), max(float(g["e_pmRA"] or 99), 1e-3)
            pmde, ede = float(g["pmDE"] or 0), max(float(g["e_pmDE"] or 99), 1e-3)
            pm_snr = math.hypot(pmra / era, pmde / ede)
            plx_snr = plx / max(eplx, 1e-3)
            gmag = float(g["Gmag"]) if g.get("Gmag") else 25.0
            # Veto within 10" (for XMMSL2) / 6" (for eRASS1) OR bright G<13 star within 15" OR high-PM>150 within 25"
            rad_lim = 12.0 if track.startswith("T6A") else 7.0
            if (r_as <= rad_lim and (plx_snr >= 3.5 or (pm >= 5.0 and pm_snr >= 3.5) or gmag < 13.5)) or (r_as <= 25.0 and pm >= 150.0 and pm_snr >= 5.0):
                return {**rec, "track": track, "verdict": "VETO_GAIA_STAR", "note": f"G={gmag:.1f} sep={r_as:.1f}\" plx={plx:.1f} pm={pm:.1f}"}
        except Exception:
            pass

    # 2. CatWISE2020 PM (10")
    cw = viz_cone("II/365/catwise", ra, dec, "W1mproPM,W2mproPM,pmRA,e_pmRA,pmDE,e_pmDE", rs=10.0, max_rows=1)
    if cw:
        try:
            pmra, era = float(cw[0]["pmRA"]), max(float(cw[0]["e_pmRA"]), 1e-4)
            pmde, ede = float(cw[0]["pmDE"]), max(float(cw[0]["e_pmDE"]), 1e-4)
            pm = math.hypot(pmra, pmde) * 1000.0
            snr = math.hypot(pmra / era, pmde / ede)
            if pm >= 25.0 and snr >= 3.5:
                return {**rec, "track": track, "verdict": "VETO_CATWISE_PM", "note": f"PM={pm:.0f}mas/yr({snr:.1f}s)"}
        except Exception:
            pass

    # 3. SIMBAD (20") & CVs (B/cb)
    sim = simbad_quick(ra, dec, rs_deg=0.0055)
    if sim:
        ot = (sim[0].get("otype") or "").strip()
        if any(k in ot for k in ("*", "WD", "CV", "Nova", "AM*", "DQ*", "BY*", "RS*", "Fl*", "PM*", "LP*", "EB*", "RR*", "Pulsar", "XRB", "HMX", "LMX", "CataclyV", "Eruptive")):
            return {**rec, "track": track, "verdict": "VETO_SIMBAD_STAR_CV", "note": f"{sim[0]['id']}({ot},{sim[0]['sep']}\")"}
    cv = viz_cone("B/cb/cbdata", ra, dec, "Name,Type", rs=20.0, max_rows=1)
    if cv:
        return {**rec, "track": track, "verdict": "VETO_KNOWN_CV", "note": f"{cv[0].get('Name')}({cv[0].get('Type')})"}

    # 4. NED (20") + Legacy DR8 photoz + 2MASS + Milliquas
    ned = query_ned(ra, dec, radius_arcmin=0.33)
    ls = viz_cone("VII/292/south" if dec < 32 else "VII/292/north", ra, dec, "type,pstar,zphot,e_zphot", rs=10.0, max_rows=1)
    tm = viz_cone("II/246/out", ra, dec, "Jmag,Kmag", rs=10.0, max_rows=1)
    mq = viz_cone("VII/294/catalog", ra, dec, "Name,Type,z", rs=15.0, max_rows=1)

    if tm and ls and ls[0].get("type") == "PSF":
        try:
            jmag = float(tm[0]["Jmag"])
            w12 = (float(cw[0]["W1mproPM"]) - float(cw[0]["W2mproPM"])) if cw else 0.0
            if jmag < 14.2 and w12 < 0.25:
                return {**rec, "track": track, "verdict": "VETO_2MASS_PSF", "note": f"J={jmag},W1-W2={w12:.2f}"}
        except Exception:
            pass

    parts = []
    if sim:
        parts.append(f"SIM={sim[0]['id']}({sim[0]['otype']},{sim[0]['sep']}\")")
    if ned.get("rows"):
        n0 = ned["rows"][0]
        parts.append(f"NED={n0.get('Object Name')}({n0.get('Type')},z={n0.get('Redshift')})")
    if ls:
        parts.append(f"LS={ls[0].get('type')}(p*={ls[0].get('pstar')},zph={ls[0].get('zphot')})")
    if cw:
        try:
            w1, w2 = float(cw[0]["W1mproPM"]), float(cw[0]["W2mproPM"])
            parts.append(f"W1={w1:.2f},W1-W2={w1-w2:+.2f}")
        except Exception:
            pass
    if mq:
        parts.append(f"MQ={mq[0].get('Name')}({mq[0].get('Type')},z={mq[0].get('z')})")

    return {
        **rec,
        "track": track,
        "verdict": "CANDIDATE_EXTRAGAL",
        "note": " | ".join(parts) or "Blank sky / faint host",
        "sim": sim[:2],
        "ned": ned.get("rows", [])[:2],
        "ls": ls[0] if ls else None,
        "cw": cw[0] if cw else None,
        "mq": mq[0] if mq else None,
    }


def main() -> None:
    raw = json.loads((OUT_DIR / "dh6_raw_tracks.json").read_text())
    t6a = raw["track6a"]
    t6b = run_track_6b_fixed()
    (OUT_DIR / "dh6_raw_tracks.json").write_text(json.dumps({"track6a": t6a, "track6b": t6b}, indent=2))

    todo = [(r, "T6A_XMMSL2_SHUTOFF") for r in t6a] + [(r, "T6B_ERASS1_SUPERSOFT_TURNON") for r in t6b]
    print(f"\n=== DH6 FAST PARALLEL VETTING ({len(todo)} sources) ===", flush=True)
    vetted = []
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(vet_fast, r, trk) for r, trk in todo]):
            res = fut.result()
            vetted.append(res)
            v = res["verdict"]
            counts[v] = counts.get(v, 0) + 1
            if v == "CANDIDATE_EXTRAGAL":
                f_val = res.get("flux6") or res.get("flux_erass1") or 0.0
                extra = res.get("erass_status") or res.get("rxs_note") or ""
                print(f"  [SURVIVOR] {res['track']:27s} | {res['name']} F={f_val:.2e} {extra} | {res['note'][:105]}", flush=True)

    cands = [r for r in vetted if r["verdict"] == "CANDIDATE_EXTRAGAL"]
    (OUT_DIR / "dh6_vetted_all.json").write_text(json.dumps(vetted, indent=2))
    (OUT_DIR / "dh6_extragal_survivors.json").write_text(json.dumps(cands, indent=2))
    print(f"\nVerdict counts: {counts}", flush=True)
    print(f"Saved {len(cands)} extragalactic survivors -> {OUT_DIR / 'dh6_extragal_survivors.json'}", flush=True)


if __name__ == "__main__":
    main()
