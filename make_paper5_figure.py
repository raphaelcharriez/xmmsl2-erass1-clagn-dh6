"""Fetch ALeRCE corrected ZTF optical light curve for HE 1106-2321 (ZTF19aaqzyfi, 2019-2026)
and exact eRASS1 multi-band fluxes for 2MASX J04574068-5030583, then render the 300-dpi
6-panel Paper #5 publication figure (fig1_dh6_clagn_contrast.png).
"""
from __future__ import annotations

import io
import json
import math
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from astropy.time import Time
from PIL import Image

from xcube.xmm_dip_vet import curl_get

OUT_DIR = Path("data/xcube/paper5_dh6_xmmsl_erass1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DH6_DIR = Path("data/xcube/dh6_erass1_allsky")
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)


def viz_fixed(cat: str, ra: float, dec: float, rs: float, cols: str) -> list[dict]:
    coord = f"{ra:.6f}{dec:+.6f}"
    url = (
        f"https://vizier.cfa.harvard.edu/viz-bin/votable?"
        f"-source={urllib.parse.quote(cat)}&-c={urllib.parse.quote(coord)}&-c.rs={rs}&-out.max=5&-out={urllib.parse.quote(cols)}&-out.add=_r"
    )
    ok, raw = curl_get(url, timeout=20)
    if not ok or b"<TABLE" not in raw:
        return []
    t = Table.read(io.BytesIO(raw), format="votable")
    return [{c: str(row[c]) for c in t.colnames} for row in t]


def fetch_alerce_lc(oid: str) -> list[dict]:
    ok, raw = curl_get(f"https://api.alerce.online/ztf/v1/objects/{oid}/detections", timeout=20)
    if not ok or not raw.strip().startswith(b"["):
        return []
    return json.loads(raw.decode("utf-8", "replace"))


def main() -> None:
    dh6 = json.loads((DH6_DIR / "dh6_top8_forensics.json").read_text())

    # 1. Exact eRASS1 multi-band for J045740 & local field exposure for HE 1106-2321 (fixed coord!)
    er_0457 = viz_fixed("J/A+A/682/A34/erass1-m", 74.419502, -50.516205, 30.0,
                        "IAUName,MJD,DetLike0,MLcts1,MLExp1,MLFlux1,e_MLFlux1,MLFluxP1,MLFluxP2,MLFluxP3,MLFluxP4")
    er_1106_nb = viz_fixed("J/A+A/682/A34/erass1-m", 167.22172, -23.63658, 600.0,
                           "IAUName,MJD,MLExp1,MLFlux1,DetLike0")
    sixdf_1106 = viz_fixed("VII/259/spectra", 167.22172, -23.63658, 15.0, "6dFGS,z,q_z")
    sixdf_0449 = viz_fixed("VII/259/spectra", 72.420418, -64.605927, 15.0, "6dFGS,z,q_z")
    sixdf_0457 = viz_fixed("VII/259/spectra", 74.419502, -50.516205, 15.0, "6dFGS,z,q_z")
    print("eRASS1 J045740:", er_0457, flush=True)
    print("eRASS1 HE1106 neighbors:", er_1106_nb[:3], flush=True)
    print("6dFGS:", {"0449": sixdf_0449, "1106": sixdf_1106, "0457": sixdf_0457}, flush=True)

    # 2. Fetch ALeRCE ZTF19aaqzyfi corrected total magnitude light curve for HE 1106-2321!
    dets = fetch_alerce_lc("ZTF19aaqzyfi")
    ztf_g, ztf_r = [], []
    for d in dets:
        mjd = d.get("mjd")
        mag = d.get("magpsf_corr") or d.get("magpsf")
        err = d.get("sigmapsf_corr_ext") or d.get("sigmapsf") or 0.05
        fid = d.get("fid")
        if mjd is not None and mag is not None and 10.0 < float(mag) < 22.0:
            yr = 1858.879 + float(mjd) / 365.25
            if fid == 1:
                ztf_g.append((yr, float(mag), float(err)))
            elif fid == 2:
                ztf_r.append((yr, float(mag), float(err)))
    ztf_g.sort()
    ztf_r.sort()
    print(f"HE 1106-2321 ZTF19aaqzyfi: N_g={len(ztf_g)}, N_r={len(ztf_r)}", flush=True)
    if ztf_g:
        by_yg = {}
        for y, m, _ in ztf_g:
            by_yg.setdefault(int(y), []).append(m)
        print("  ZTF g annual median:", {y: round(float(np.median(v)), 3) for y, v in sorted(by_yg.items())}, flush=True)
    if ztf_r:
        by_yr = {}
        for y, m, _ in ztf_r:
            by_yr.setdefault(int(y), []).append(m)
        print("  ZTF r annual median:", {y: round(float(np.median(v)), 3) for y, v in sorted(by_yr.items())}, flush=True)

    # 3. Compute exact cosmological luminosities
    dl_0449 = COSMO.luminosity_distance(0.060).to("cm").value
    dl_1106 = COSMO.luminosity_distance(0.0815).to("cm").value
    dl_0457 = COSMO.luminosity_distance(0.089363).to("cm").value
    phys = {
        "IRAS_04493": {
            "z": 0.060,
            "D_L_Mpc": round(COSMO.luminosity_distance(0.060).value, 1),
            "Lx_xmmsl": 3.27e-12 * 4 * math.pi * dl_0449 ** 2,
            "Lx_erass1": 6.82e-14 * 4 * math.pi * dl_0449 ** 2,
            "drop": 47.9,
            "erass1_date": "2019-12-18",
        },
        "HE_1106": {
            "z": 0.0815,
            "D_L_Mpc": round(COSMO.luminosity_distance(0.0815).value, 1),
            "Lx_xmmsl": 2.685e-12 * 4 * math.pi * dl_1106 ** 2,
            "Lx_erass1_ul": 4.5e-14 * 4 * math.pi * dl_1106 ** 2,
            "drop_gt": 59.7,
            "erass1_nb": er_1106_nb[:3],
            "ztf_g_n": len(ztf_g),
            "ztf_r_n": len(ztf_r),
        },
        "J045740": {
            "z": 0.089363,
            "D_L_Mpc": round(COSMO.luminosity_distance(0.089363).value, 1),
            "Lx_xmmsl": 3.123e-12 * 4 * math.pi * dl_0457 ** 2,
            "Lx_2sxps": 4.15e-13 * 4 * math.pi * dl_0457 ** 2,
            "Lx_erass1": 1.264e-13 * 4 * math.pi * dl_0457 ** 2,
            "drop": 24.7,
            "erass1": er_0457,
            "erass1_date": Time(float(er_0457[0]["MJD"]), format="mjd").iso[:10] if (er_0457 and er_0457[0].get("MJD")) else "2020",
        },
    }
    print("PHYSICS:", json.dumps(phys, indent=2), flush=True)
    (OUT_DIR / "paper5_final_verified.json").write_text(json.dumps(phys, indent=2))

    # 4. Render 300-dpi 6-panel Paper #5 figure (3 columns x 2 rows: Top=X-ray, Bottom=14-yr MIR + Optical/Host!)
    plt.rcParams.update({"font.size": 8.2, "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in"})
    fig = plt.figure(figsize=(12.4, 7.0), dpi=300)
    gs = fig.add_gridspec(2, 3, wspace=0.25, hspace=0.32, left=0.062, right=0.935, top=0.855, bottom=0.085)

    er0457_yr = (1858.879 + float(er_0457[0]["MJD"]) / 365.25) if (er_0457 and er_0457[0].get("MJD")) else 2020.1
    er1106_yr = (1858.879 + float(er_1106_nb[0]["MJD"]) / 365.25) if (er_1106_nb and er_1106_nb[0].get("MJD")) else 2020.4

    # --- COL 1: IRAS 04493-6441 (Intrinsic Fade) ---
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.errorbar([2012.78], [3.27], yerr=[1.15], fmt="o", ms=7.5, color="#1f4e79", capsize=3, label="XMMSL2 (0.2–2 keV)")
    ax00.errorbar([2019.96], [0.0682], yerr=[0.0090], fmt="D", ms=7.0, color="#e67e22", capsize=3, label="eRASS1 (0.2–2.3 keV)")
    ax00.plot([2012.78, 2019.96], [3.27, 0.0682], "--", lw=1.1, color="#1f4e79", alpha=0.6)
    ax00.set_yscale("log")
    ax00.set_ylim(0.025, 10.0)
    ax00.set_xlim(2001.0, 2025.8)
    ax00.set_ylabel("Soft X-ray Flux ($10^{-12}$ cgs)")
    ax00.set_title("(a) IRAS 04493-6441 ($z=0.060$)\nIntrinsic 48× X-Ray Drop", fontsize=8.8, fontweight="bold")
    ax00.annotate("48× drop\n(unabsorbed)", xy=(2019.96, 0.068), xytext=(2004.0, 0.085),
                  arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0), fontsize=7.5, fontweight="bold", color="#1f4e79")
    ax00.grid(alpha=0.22, which="both")
    ax00.legend(loc="upper right", fontsize=6.5)

    # Inset cutout of IRAS 04493-6441 in panel (a) bottom-left? Better: top-left!
    ins0 = ax00.inset_axes([0.03, 0.44, 0.30, 0.50])
    ins0.imshow(Image.open(DH6_DIR / "cutouts/XMMSL2_J044941_3m643625_lsdr10.jpg"))
    ins0.add_patch(Circle((100, 100), 12, fill=False, ec="#00ff88", lw=1.0))
    ins0.set_xticks([]); ins0.set_yticks([])

    ax10 = fig.add_subplot(gs[1, 0])
    mir0 = dh6["XMMSL2 J044941.3-643625"]["mir"]
    y0 = [v["year"] for v in mir0]
    ax10.errorbar(y0, [v["w1"] for v in mir0], yerr=[v["w1_err"] for v in mir0], fmt="o-", ms=3.5, lw=1.1, color="#27ae60", label="WISE W1")
    ax10.errorbar(y0, [v["w2"] for v in mir0], yerr=[v["w2_err"] for v in mir0], fmt="s-", ms=3.5, lw=1.1, color="#c0392b", label="WISE W2")
    ax10.axvline(2012.78, color="#1f4e79", ls="--", lw=0.8, alpha=0.55)
    ax10.axvline(2019.96, color="#e67e22", ls="--", lw=0.9, alpha=0.75)
    ax10.invert_yaxis()
    ax10.set_xlim(2009.8, 2025.2)
    ax10.set_ylabel("WISE Mag (Vega)")
    ax10.set_xlabel("Year (UTC)")
    ax10.set_title("(d) Synchronized >80σ MIR Fade", fontsize=8.8, fontweight="bold")
    ax10.text(2015.0, 10.90, "ΔW1=+0.34, ΔW2=+0.33\nmin at eRASS1 (2019.9)", ha="center", fontsize=6.8, color="#922b21",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c0392b", alpha=0.88))
    ax10.grid(alpha=0.22)
    ax10.legend(loc="lower left", fontsize=6.6)

    # --- COL 2: 2MASX J04574068-5030583 (3-Mission Intrinsic Fade) ---
    ax01 = fig.add_subplot(gs[0, 1])
    ax01.errorbar([2002.62], [3.12], yerr=[0.91], fmt="o", ms=7.5, color="#1f4e79", capsize=3, label="XMMSL2 (2002)")
    ax01.errorbar([2012.1], [0.415], yerr=[0.061], fmt="^", ms=7.2, color="#8e44ad", capsize=3, label="Swift 2SXPS (2010–13)")
    ax01.errorbar([er0457_yr], [0.126], yerr=[0.019], fmt="D", ms=7.0, color="#e67e22", capsize=3, label="eRASS1 (2020)")
    ax01.plot([2002.62, 2012.1, er0457_yr], [3.12, 0.415, 0.126], "--", lw=1.1, color="#1f4e79", alpha=0.6)
    ax01.set_yscale("log")
    ax01.set_ylim(0.025, 10.0)
    ax01.set_xlim(2001.0, 2025.8)
    ax01.set_title("(b) 2MASX J04574068-5030583 ($z=0.089$)\n3-Mission 25× X-Ray Decay", fontsize=8.8, fontweight="bold")
    ax01.grid(alpha=0.22, which="both")
    ax01.legend(loc="upper right", fontsize=6.3)

    ins1 = ax01.inset_axes([0.04, 0.06, 0.30, 0.50])
    ins1.imshow(Image.open(DH6_DIR / "cutouts/XMMSL2_J045740_2m503056_lsdr10.jpg"))
    ins1.add_patch(Circle((100, 100), 12, fill=False, ec="#00ff88", lw=1.0))
    ins1.set_xticks([]); ins1.set_yticks([])

    ax11 = fig.add_subplot(gs[1, 1])
    mir1 = dh6["XMMSL2 J045740.2-503056"]["mir"]
    y1 = [v["year"] for v in mir1]
    ax11.errorbar(y1, [v["w1"] for v in mir1], yerr=[v["w1_err"] for v in mir1], fmt="o-", ms=3.5, lw=1.1, color="#27ae60", label="WISE W1")
    ax11.errorbar(y1, [v["w2"] for v in mir1], yerr=[v["w2_err"] for v in mir1], fmt="s-", ms=3.5, lw=1.1, color="#c0392b", label="WISE W2")
    ax11.axvline(2012.1, color="#8e44ad", ls="--", lw=0.8, alpha=0.55)
    ax11.axvline(er0457_yr, color="#e67e22", ls="--", lw=0.9, alpha=0.75)
    ax11.invert_yaxis()
    ax11.set_xlim(2009.8, 2025.2)
    ax11.set_xlabel("Year (UTC)")
    ax11.set_title("(e) Monotonic >12σ Torus Cooling", fontsize=8.8, fontweight="bold")
    ax11.text(2015.4, 12.68, "ΔW2=+0.33 mag\nW1-W2: +0.44→+0.30", ha="center", fontsize=6.8, color="#922b21",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c0392b", alpha=0.88))
    ax11.grid(alpha=0.22)
    ax11.legend(loc="lower left", fontsize=6.6)

    # --- COL 3: HE 1106-2321 (Opposite Physics: >60x X-Ray Disappearance at MIR Peak!) ---
    ax02 = fig.add_subplot(gs[0, 2])
    ax02.errorbar([2004.94], [2.685], yerr=[0.63], fmt="o", ms=7.5, color="#1f4e79", capsize=3, label="XMMSL2 (18 cts, ML=94)")
    ax02.errorbar([er1106_yr], [0.045], yerr=[0.018], uplims=True, fmt="v", ms=7.5, color="#c0392b", capsize=3, label="eRASS1 3σ UL (<4.5e-14)")
    ax02.plot([2004.94, er1106_yr], [2.685, 0.045], "--", lw=1.1, color="#c0392b", alpha=0.65)
    ax02.set_yscale("log")
    ax02.set_ylim(0.025, 10.0)
    ax02.set_xlim(2001.0, 2025.8)
    ax02.set_title("(c) HE 1106-2321 ($z=0.082$, Edge-On)\n>60× X-Ray Disappearance at MIR Peak", fontsize=8.8, fontweight="bold")
    ax02.annotate(">60× vanished!\n(3.5′ nb=4.6e-14)", xy=(er1106_yr, 0.048), xytext=(2010.8, 0.075),
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=7.1, fontweight="bold", color="#c0392b")
    ax02.grid(alpha=0.22, which="both")
    ax02.legend(loc="upper right", fontsize=6.3)

    ins2 = ax02.inset_axes([0.04, 0.06, 0.30, 0.50])
    ins2.imshow(Image.open(DH6_DIR / "cutouts/XMMSL2_J110853_1m233812_lsdr10.jpg"))
    ins2.add_patch(Circle((100, 100), 12, fill=False, ec="#00ff88", lw=1.0))
    ins2.set_xticks([]); ins2.set_yticks([])

    ax12 = fig.add_subplot(gs[1, 2])
    mir2 = dh6["XMMSL2 J110853.1-233812"]["mir"]
    y2 = [v["year"] for v in mir2]
    ax12.errorbar(y2, [v["w1"] for v in mir2], yerr=[v["w1_err"] for v in mir2], fmt="o-", ms=3.5, lw=1.1, color="#27ae60", label="WISE W1")
    ax12.errorbar(y2, [v["w2"] for v in mir2], yerr=[v["w2_err"] for v in mir2], fmt="s-", ms=3.5, lw=1.1, color="#c0392b", label="WISE W2")
    ax12.axvline(er1106_yr, color="#c0392b", ls="--", lw=0.9, alpha=0.75)
    ax12.invert_yaxis()
    ax12.set_xlim(2009.8, 2025.8)
    ax12.set_xlabel("Year (UTC)")
    ax12.set_title("(f) Torus Peak During eRASS1 + ZTF Active", fontsize=8.8, fontweight="bold")
    ax12.text(2015.4, 9.76, "MIR -0.35 mag BRIGHTER\nat 2020 eRASS1 disappearance!", ha="center", fontsize=6.5, color="#1f4e79",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1f4e79", alpha=0.90))
    # Overlay ZTF r-band annual median on secondary right y-axis if available!
    if ztf_r:
        ax12_r = ax12.twinx()
        by_yr = {}
        for yv, mv, _ in ztf_r:
            by_yr.setdefault(int(yv), []).append(mv)
        zy = sorted(by_yr)
        zm = [float(np.median(by_yr[k])) for k in zy]
        ax12_r.plot([k + 0.5 for k in zy], zm, "^--", ms=4.0, lw=1.0, color="#2980b9", alpha=0.88, label="ZTF r (right axis)")
        ax12_r.invert_yaxis()
        ax12_r.set_ylabel("ZTF $r$ Mag (AB)", fontsize=7.8, color="#2980b9")
        ax12_r.tick_params(axis="y", labelcolor="#2980b9", labelsize=7.2)
        ax12_r.legend(loc="lower right", fontsize=6.2)
    ax12.grid(alpha=0.22)
    ax12.legend(loc="lower left", fontsize=6.4)

    fig.suptitle("Contrasting Extreme X-Ray State Transitions in XMMSL2 → eRASS1: Intrinsic Shut-Offs vs. X-Ray-Weak Quenching",
                 fontsize=10.8, fontweight="bold", y=0.96)
    fig_p = OUT_DIR / "fig1_dh6_clagn_contrast.png"
    fig.savefig(fig_p, dpi=300)
    plt.close(fig)
    print(f"Saved 300-dpi Paper #5 figure -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
