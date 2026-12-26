"""DH6 Deep Multi-Mission & 14-Year MIR (AllWISE+NEOWISE-R) Forensic Verification
of Top 8 Extragalactic Survivors from Track 6A (XMMSL2c -> eRASS1) & Track 6B (eRASS1 -> 2RXS).
"""
from __future__ import annotations

import json
import math
import subprocess
import urllib.parse
from pathlib import Path

import numpy as np

from xcube.dh5_complete_verification import gator_allwise_mep, viz_cat
from xcube.dh5_precision_deepdive import gator_neowise
from xcube.xmm_dip_vet import curl_get, query_ned, sep_arcsec
from xcube.xmm_eclipse_probe import xsa_query

OUT_DIR = Path("data/xcube/dh6_erass1_allsky")
CUT_DIR = OUT_DIR / "cutouts"
CUT_DIR.mkdir(parents=True, exist_ok=True)
SURV = json.loads((OUT_DIR / "dh6_extragal_survivors.json").read_text())
BY_NAME = {r["name"]: r for r in SURV}

TOP8 = [
    "XMMSL2 J044941.3-643625",
    "XMMSL2 J110853.1-233812",
    "XMMSL2 J045740.2-503056",
    "XMMSL2 J132854.1-321618",
    "XMMSL2 J113251.0+142830",
    "1eRASS J190138.4-491751",
    "XMMSL2 J015944.2-791430",
    "XMMSL2 J001001.5-430935",
]


def check_5xmm(ra: float, dec: float, r_arcsec: float = 25.0) -> list[dict]:
    r_deg = r_arcsec / 3600.0
    q = (
        "SELECT iauname, obs_id, mjd_first, ep_flux, ep_flux_err, pn_cts, ep_hr2, ep_hr3, sum_flag "
        "FROM xsa.v_epic_source_cat "
        f"WHERE obs_id IS NOT NULL AND 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{r_deg:.6f})) "
        "ORDER BY mjd_first ASC"
    )
    try:
        return xsa_query(q, timeout=25)
    except Exception:
        return []


def main() -> None:
    report = {}
    for name in TOP8:
        rec = BY_NAME.get(name)
        if not rec:
            continue
        ra, dec = float(rec["ra"]), float(rec["dec"])
        print(f"\n================================================================", flush=True)
        print(f"DH6 FORENSICS: {name}  ({ra:.5f}, {dec:+.5f})  [{rec['track']}]", flush=True)
        print(f"  Slew/eRASS1: F6={rec.get('flux6')} scts6={rec.get('scts6')} ml6={rec.get('ml6')} date={rec.get('date')} | eRASS1={rec.get('erass1') or rec.get('flux_erass1')}", flush=True)
        print(f"  Note: {rec['note']}", flush=True)

        # 1. ALL XMMSL2c rows + ROSAT 2RXS + 2SXPS + 5XMM-DR15
        xmmsl_all = viz_cat("IX/53/xmmsl2c", ra, dec, rs=30.0, max_rows=5)
        rxs = viz_cat("J/A+A/588/A103/cat2rxs", ra, dec, rs=45.0, max_rows=2)
        sxps = viz_cat("IX/58/2sxps", ra, dec, rs=20.0, max_rows=2)
        xmm5 = check_5xmm(ra, dec, 25.0)
        glade = viz_cat("VII/281/glade2", ra, dec, rs=20.0, max_rows=2)
        ned = query_ned(ra, dec, radius_arcmin=0.4)

        print(f"  XMMSL2c slews ({len(xmmsl_all)}): {[(x.get('DateS'), x.get('SctsB6'), x.get('DetMLB6')) for x in xmmsl_all]}", flush=True)
        if rxs:
            print(f"  ROSAT 2RXS: {rxs[0]}", flush=True)
        if sxps:
            print(f"  Swift 2SXPS: {sxps[0]}", flush=True)
        if xmm5:
            x_summ = [(x["obs_id"], round(1858.879 + float(x["mjd_first"]) / 365.25, 2), round(float(x["ep_flux"]) * 1e12, 4)) for x in xmm5[:6]]
            print(f"  5XMM-DR15 ({len(xmm5)} obs, 1e-12 cgs): {x_summ}", flush=True)
        if glade:
            print(f"  GLADE: {glade[0]}", flush=True)
        for nr in ned.get("rows", [])[:3]:
            print(f"  NED: {nr}", flush=True)

        # 2. AllWISE 2010 + NEOWISE-R 2014-2024 MIR light curve (using 8" cone? No, 3.5" around optical/WISE position if known!)
        # If NED/GLADE has exact galaxy coordinates, center MIR query on the galaxy!
        q_ra, q_dec = ra, dec
        if glade:
            try:
                q_ra, q_dec = float(glade[0]["RAJ2000"]), float(glade[0]["DEJ2000"])
            except Exception:
                pass
        aw = gator_allwise_mep(q_ra, q_dec, 6.0)
        neo = gator_neowise(q_ra, q_dec, 6.0)
        all_mir = sorted(aw + neo, key=lambda x: x["year"])
        print(f"  WISE/NEOWISE visits (2010-2024): {len(all_mir)}", flush=True)
        if all_mir:
            w1s = [v["w1"] for v in all_mir]
            w2s = [v["w2"] for v in all_mir if v["w2"] is not None]
            print(
                f"    W1: {min(w1s):.3f}..{max(w1s):.3f} (ΔW1={max(w1s)-min(w1s):.3f} mag) | "
                f"W2: {min(w2s):.3f}..{max(w2s):.3f} (ΔW2={max(w2s)-min(w2s):.3f} mag)",
                flush=True,
            )
            # Print compact yearly summary (first, min, max, last, plus all if ΔW2 >= 0.35)
            show = all_mir if (max(w2s) - min(w2s) >= 0.35 or max(w1s) - min(w1s) >= 0.30) else (all_mir[:2] + all_mir[-2:])
            for v in show:
                print(f"    {v['year']:7.2f} (n={v['n']:2d}): W1={v['w1']:.3f}±{v['w1_err']:.3f}  W2={v['w2']}±{v['w2_err']}  W1-W2={v['w1_w2']}", flush=True)

        # 3. Legacy DR10 45" cutout
        tag = name.replace(" ", "_").replace("+", "p").replace("-", "m").replace(".", "_")
        cut_p = CUT_DIR / f"{tag}_lsdr10.jpg"
        url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={q_ra:.6f}&dec={q_dec:.6f}&layer=ls-dr10&pixscale=0.22&size=200"
        subprocess.run(["curl", "-fsSL", "--max-time", "18", "-o", str(cut_p), url], capture_output=True)

        report[name] = {
            "rec": rec,
            "xmmsl_all": xmmsl_all,
            "rxs": rxs,
            "sxps": sxps,
            "xmm5": xmm5[:8],
            "glade": glade,
            "ned": ned.get("rows", [])[:4],
            "mir": all_mir,
            "cutout": str(cut_p) if cut_p.exists() and cut_p.stat().st_size > 1000 else None,
        }

    (OUT_DIR / "dh6_top8_forensics.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {OUT_DIR / 'dh6_top8_forensics.json'}", flush=True)


if __name__ == "__main__":
    main()
