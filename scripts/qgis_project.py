"""Fills scripts/qgis/quarry_site_template.qgs in for one run and writes a .qgz.

The template is a normal QGIS project made in QGIS (scripts/qgis/build_template.py)
with data paths relative to the project (./data/...). Here only plain XML is
edited: CRS, extents, layout scale/grid/scale bar, expansion categories (one
colour per photo date) and the texts. No QGIS installation is needed.
"""
from __future__ import annotations

import copy
import math
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

SCALES = [2500, 5000, 7500, 10000, 12500, 15000, 20000, 25000, 30000, 40000, 50000, 75000, 100000]
NICE = [1, 2, 2.5, 5]


def _nice(v):
    e = 10 ** math.floor(math.log10(v))
    for n in NICE + [10]:
        if n * e >= v:
            return n * e
    return 10 * e


def _ramp(n):
    """Early dates purple-blue, late dates yellow-red (viridis-like, then red for the latest)."""
    stops = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37), (230, 80, 30)]
    out = []
    for i in range(n):
        t = i / max(n - 1, 1) * (len(stops) - 1)
        k = min(int(t), len(stops) - 2)
        f = t - k
        out.append(tuple(int(round(stops[k][j] * (1 - f) + stops[k + 1][j] * f)) for j in range(3)))
    return out


def _set_option(sym, name, value):
    for o in sym.iter("Option"):
        if o.get("name") == name:
            o.set("value", value)


def _crs_xml(epsg):
    from pyproj import CRS
    c = CRS.from_epsg(epsg)
    return {"wkt": c.to_wkt("WKT2_2019"), "proj4": c.to_proj4() or "", "authid": f"EPSG:{epsg}",
            "description": c.name, "projectionacronym": "utm" if "UTM" in c.name else "",
            "ellipsoidacronym": "EPSG:7030", "geographicflag": "false"}


def write_project(template, out_dir, meta, info, qc, log=None, name="quarry_site"):
    template, out_dir = Path(template), Path(out_dir)
    e = meta["extent"]
    epsg = int(info["epsg"])
    txt = template.read_text(encoding="utf-8")
    title = qc.get("title") or "Quarry site plan"
    dates = info.get("dates") or []
    sub = (f"{meta['crs']} (UTM), metres. Model origin E {meta['origin_x']:.0f} N {meta['origin_y']:.0f} "
           f"(Rhino/Blender local 0,0). Contours every {qc['contour_interval_m']:g} m, index every "
           f"{int(qc['index_every']) * qc['contour_interval_m']:g} m.")
    notes = ("Contours and hillshade come from the Quarry Maker terraced model (step 7): it is an INTERPRETED "
             "model, built from your bench lines and the satellite photo on top of the measured 30 m DEM "
             f"({meta.get('dem', {}).get('source', 'COP30') if isinstance(meta.get('dem'), dict) else 'COP30'}). "
             "Bench floors are modelled flat at estimated heights; they are not surveyed.\n"
             "Quarry outlines: quarry area found on each distinct archived photo (Esri Wayback release date; "
             "the photo was taken somewhat earlier)" + (f": {', '.join(dates)}." if dates else ".") + "\n"
             "Grid: UTM coordinates in metres, lines every [GRID] m, ticks every 100 m.")
    sources = ("Satellite: Esri World Imagery (Esri, Maxar, Earthstar Geographics, GIS User Community). "
               "Elevation: Copernicus DEM GLO-30 (ESA/Airbus) via OpenTopography. "
               "Roads, buildings, water: © OpenStreetMap contributors (ODbL). Model: Quarry Maker.")
    for k, v in (("{{TITLE}}", title), ("{{SUBTITLE}}", sub), ("{{NOTES}}", notes), ("{{SOURCES}}", sources)):
        txt = txt.replace(k, v.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;"))
    root = ET.fromstring(txt)

    # ---- CRS of the site everywhere the template used its own projected CRS
    cx = _crs_xml(epsg)
    for srs in root.iter("spatialrefsys"):
        aid = srs.findtext("authid") or ""
        if aid.startswith("EPSG:326") or aid.startswith("EPSG:327") or aid == f"EPSG:{epsg}":
            for ch in list(srs):
                srs.remove(ch)
            for k, v in cx.items():
                ET.SubElement(srs, k).text = v
    # stale layer extents: QGIS recomputes them from the data
    for ml in root.iter("maplayer"):
        for tag in ("extent", "wgs84extent"):
            for el in ml.findall(tag):
                ml.remove(el)

    # ---- expansion: one category per photo date
    cols = _ramp(len(dates)) if dates else []
    for ml in root.iter("maplayer"):
        ds = ml.findtext("datasource") or ""
        if "expansion.gpkg" not in ds:
            continue
        rend = ml.find("renderer-v2")
        cats, syms = rend.find("categories"), rend.find("symbols")
        proto = copy.deepcopy(syms[0])
        filled = "first_seen" in ds
        for el in list(cats):
            cats.remove(el)
        for el in list(syms):
            syms.remove(el)
        for i, dt in enumerate(dates or ["none"]):
            ET.SubElement(cats, "category", {"value": dt, "type": "string", "symbol": str(i), "render": "true",
                                             "uuid": "{" + str(uuid.uuid4()) + "}", "label": dt})
            s = copy.deepcopy(proto)
            s.set("name", str(i))
            r, g, b = cols[i] if cols else (200, 0, 0)
            if filled:
                _set_option(s, "color", f"{r},{g},{b},150")
            else:
                _set_option(s, "outline_color", f"{r},{g},{b},255")
            syms.append(s)

    # ---- layout: scale, extent, grid, scale bar
    lay = {"paper": "A1"}
    mp = next(i for i in root.iter("LayoutItem") if i.get("id") == "Main map")
    wmm, hmm = [float(v) for v in mp.get("size").split(",")[:2]]
    w_m, h_m = e["xmax"] - e["xmin"], e["ymax"] - e["ymin"]
    need = max(w_m / (wmm / 1000.0), h_m / (hmm / 1000.0))
    sc = qc.get("layout_scale", "auto")
    scale = int(sc) if str(sc).lower() != "auto" else next((s for s in SCALES if s >= need * 0.99), int(_nice(need)))
    cxm, cym = (e["xmin"] + e["xmax"]) / 2, (e["ymin"] + e["ymax"]) / 2
    hw, hh = wmm / 1000.0 * scale / 2, hmm / 1000.0 * scale / 2
    ext = mp.find("Extent")
    ext.set("xmin", f"{cxm - hw:.3f}"); ext.set("xmax", f"{cxm + hw:.3f}")
    ext.set("ymin", f"{cym - hh:.3f}"); ext.set("ymax", f"{cym + hh:.3f}")
    grid_m = _nice(scale * 0.03)                # lines ~30 mm apart on paper
    tick_m = grid_m / 5
    for gr in mp.iter("ComposerMapGrid"):
        v = grid_m if gr.get("name") == "UTM grid" else tick_m
        gr.set("intervalX", f"{v:g}")
        gr.set("intervalY", f"{v:g}")
    seg = _nice(scale * 0.018)                  # scale bar segments ~18 mm
    for it in root.iter("LayoutItem"):
        if it.get("id") == "Scale bar":
            it.set("numUnitsPerSegment", f"{seg:g}")
        if it.get("id") == "Notes":
            it.set("labelText", (it.get("labelText") or "").replace("[GRID]", f"{grid_m:g}"))
    lay.update(scale=scale, grid_m=int(grid_m), tick_m=tick_m, segment_m=seg)

    # ---- map canvas start view: the whole site
    for pv in root.iter("ProjectViewSettings"):
        for dv in pv.iter("DefaultViewExtent"):
            dv.set("xmin", str(e["xmin"])); dv.set("ymin", str(e["ymin"]))
            dv.set("xmax", str(e["xmax"])); dv.set("ymax", str(e["ymax"]))
    for t in root.iter("title"):
        t.text = title
        break

    qgs = out_dir / f"{name}.qgs"
    ET.ElementTree(root).write(qgs, encoding="utf-8", xml_declaration=False)
    body = qgs.read_bytes()
    qgz = out_dir / f"{name}.qgz"
    with zipfile.ZipFile(qgz, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.qgs", b"<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n" + body)
    qgs.unlink()
    if log:
        log.info("QGIS project %s: layout A1 at 1:%s, grid %g m, %d expansion dates", qgz.name, f"{scale:,}",
                 grid_m, len(dates))
    return qgz, lay


def readme(meta, info, lay):
    o = info.get("osm", {})
    return f"""# QGIS project (Quarry Maker step 10)

Open **quarry_site.qgz** in QGIS 3.34 or newer (double-click, or Project > Open).
Keep the `data` folder next to it; paths are relative, so the whole folder can be moved or zipped.

- Coordinate system: {meta['crs']} (UTM), metres. Model origin E {meta['origin_x']:.0f} N {meta['origin_y']:.0f}
  = local 0,0 of the Rhino and Blender files.
- Print layout: Project > Layouts > **Site plan A1** (A1 landscape, 1:{lay['scale']:,}), with a UTM grid every
  {lay['grid_m']:,} m, coordinates on all four edges, {lay['tick_m']:g} m ticks, north arrow, scale bar, legend and notes.
  Export it with Layout > Export as PDF. Change the scale in the map item's properties; the grid stays.

## Layers
| Group | Layer | Source |
|---|---|---|
| Quarry Maker model | Contours 1 m - terraced model (labelled every 5 m) | step 7 terraced model, **interpreted** |
| | Contours 1 m - measured DEM (hidden) | 30 m DEM, smoothed |
| | Quarry outline by photo date / growth (first seen) | step 9, {len(info.get('dates', []))} photo dates |
| | Your bench lines, quarry area (hidden) | your Rhino drawing, step 7 |
| OpenStreetMap | places, roads, railways, streams, buildings, water, land use | © OpenStreetMap contributors (ODbL): {', '.join(f'{k} {v}' for k, v in o.items() if v) or 'none downloaded'} |
| Relief | Hillshade - terraced model (multiplied over the photo) | step 7 terraced model, **interpreted** |
| | Hillshade - measured DEM, elevation colours (hidden) | |
| Satellite | quarry hi-res (zoom 18, ~0.5 m), whole site (zoom 17) | Esri World Imagery |
| | Esri World Imagery and OpenStreetMap online (hidden) | need internet |

OpenStreetMap is thin in this area; the online OSM layer shows the same data as a map.
The terraced model is an interpretation (flat bench floors at estimated heights), not a survey.
{''.join('- ' + n + chr(10) for n in info.get('notes', []))}"""
