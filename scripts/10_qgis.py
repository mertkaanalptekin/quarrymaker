"""Stage 10 - QGIS project of the site.

Writes exchange/qgis/vNNN/quarry_site.qgz plus its data folder (relative
paths, so the folder can be moved or zipped as a whole):

  data/satellite_detail.tif   hi-res photo of the quarry (step 07, zoom 18), JPEG GeoTIFF + overviews
  data/satellite_site.tif     photo of the whole site (step 03, zoom 17)
  data/dem_measured.tif       measured DEM (30 m, as in terrain/00_base)
  data/dem_terraced.tif       interpreted terraced model (step 07), 1 m, interpolated from its triangles
  data/contours.gpkg          1 m contours: terraced_1m sliced from the model's triangles (interpreted),
                              measured_1m from the 30 m DEM
  data/expansion.gpkg         quarry outline per photo date and the area first seen on each (step 09)
  data/plan.gpkg              your bench lines and the quarry area (step 07)
  data/osm.gpkg               OpenStreetMap roads, buildings, water, land use, places

The project has hillshades (QGIS hillshade renderer on the DEMs), the
contours with labelled 5 m index lines, the expansion by date, OSM layers,
the photos plus online Esri World Imagery / OSM basemaps (hidden), and an A1
print layout with a UTM grid and coordinate ruler on the frame, north arrow,
scale bar, legend and notes. It is built from scripts/qgis/quarry_site_template.qgs
(made in QGIS by scripts/qgis/build_template.py), so no QGIS is needed here.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DEFAULTS = {"enabled": True, "contour_interval_m": 1.0, "index_every": 5, "osm": True,
            "layout_scale": "auto", "terraced_raster_m": 1.0, "title": "Quarry site plan"}
TEMPLATE = Path(__file__).resolve().parent / "qgis" / "quarry_site_template.qgs"


def _latest(root: Path, sub: str, run_id: str, must: str) -> Path | None:
    """Folder of this run, else the newest earlier run that has `must`."""
    base = root / sub
    p = base / run_id
    if (p / must).exists() or any(p.glob(must)):
        return p
    if base.exists():
        for q in sorted(base.iterdir(), reverse=True):
            if q.is_dir() and ((q / must).exists() or any(q.glob(must))):
                return q
    return None


def _write_rgb(src_path, dst_path, log):
    """RGB photo as a tiled JPEG GeoTIFF with overviews (fast in QGIS, small)."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(src_path) as s:
        prof = s.profile.copy()
        prof.update(driver="GTiff", count=3, dtype="uint8", compress="JPEG", photometric="YCBCR",
                    jpeg_quality=88, tiled=True, blockxsize=512, blockysize=512, nodata=None, BIGTIFF="IF_SAFER")
        prof.pop("interleave", None)
        with rasterio.open(dst_path, "w", **prof) as d:
            for _, win in s.block_windows(1):
                d.write(s.read([1, 2, 3], window=win), window=win)
            n = max(s.width, s.height)
            f = [2 ** k for k in range(1, 12) if n / 2 ** k >= 256]
            d.build_overviews(f, Resampling.average)
            d.update_tags(ns="rio_overview", resampling="average")
    log.info("Photo %s: %.0f MB", dst_path.name, dst_path.stat().st_size / 1e6)


def _write_dem(src_path, dst_path):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(src_path) as s:
        prof = s.profile.copy()
        prof.update(driver="GTiff", dtype="float32", compress="DEFLATE", predictor=3, tiled=True,
                    blockxsize=256, blockysize=256)
        with rasterio.open(dst_path, "w", **prof) as d:
            d.write(s.read(1).astype("float32"), 1)
            n = max(s.width, s.height)
            f = [2 ** k for k in range(1, 12) if n / 2 ** k >= 256]
            if f:
                d.build_overviews(f, Resampling.average)


def prepare_data(paths, cfg, qc, out, meta, log):
    import numpy as np
    import rasterio
    from shapely.geometry import LineString, MultiPolygon, Polygon, shape
    from shapely.ops import unary_union

    import gis_io as G

    d = out / "data"
    d.mkdir(parents=True, exist_ok=True)
    epsg = int(str(meta["crs"]).split(":")[-1])
    info = {"epsg": epsg, "layers": {}, "notes": []}

    # ---- photos
    det = sorted(paths.processed.glob("ortho_detail_z*.tif"))
    if det:
        _write_rgb(det[-1], d / "satellite_detail.tif", log)
    _write_rgb(paths.processed / "ortho_utm.tif", d / "satellite_site.tif", log)
    if not det:
        shutil.copy(d / "satellite_site.tif", d / "satellite_detail.tif")
        info["notes"].append("No zoom-18 detail photo (run step 7): the detail layer repeats the site photo.")

    # ---- DEMs
    _write_dem(paths.processed / "dem_utm.tif", d / "dem_measured.tif")
    terr = _latest(paths.root, "terrain/10_terraces", paths.run_id, "terraces_dem.tif")
    tin = None
    if terr is not None and (terr / "terrain_tin.npz").exists():
        # the vector model itself: 1 m raster interpolated inside its triangles (no 2 m stair steps)
        import vectormesh as VM
        from rasterio.transform import from_origin
        z_ = np.load(terr / "terrain_tin.npz")
        tin = {"verts": z_["verts"], "tris": z_["tris"]}
        e = meta["extent"]
        r1 = float(qc["terraced_raster_m"])
        W1, H1 = int(round((e["xmax"] - e["xmin"]) / r1)), int(round((e["ymax"] - e["ymin"]) / r1))
        tf1 = from_origin(e["xmin"], e["ymax"], r1, r1)
        # beyond 40 m from your lines the model is the measured DEM: use it there with cubic
        # interpolation (smooth slopes: no 10 m TIN facets, no 30 m bilinear creases in the hillshade)
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
        zd = np.zeros((H1, W1), "float64")
        with rasterio.open(paths.processed / "dem_utm.tif") as s_:
            reproject(rasterio.band(s_, 1), zd, src_transform=s_.transform, src_crs=s_.crs, dst_transform=tf1,
                      dst_crs=meta["crs"], resampling=Resampling.cubic)
        zt = VM.tin_raster(tin, tf1, (H1, W1), fill=zd)
        ul = Path(cfg.get("terraces", {}).get("user_lines") or "")
        lines_xy = []
        if str(ul) not in ("", "."):
            import walls as WL
            ul = ul if ul.is_absolute() else paths.root / ul
            if ul.exists():
                lines_xy = WL.read_user_lines(ul, (meta["origin_x"], meta["origin_y"]))
        if lines_xy:
            from rasterio import features
            near = features.rasterize([(LineString(a).buffer(40.0), 1) for a in lines_xy if len(a) >= 2],
                                      out_shape=(H1, W1), transform=tf1).astype(bool)
            zt[~near] = zd[~near]
        del zd
        prof = {"driver": "GTiff", "width": W1, "height": H1, "count": 1, "dtype": "float32", "crs": meta["crs"],
                "transform": tf1, "nodata": None}
        tmp = d / "_terraced_tmp.tif"
        with rasterio.open(tmp, "w", **prof) as t_:
            t_.write(zt.astype("float32"), 1)
        _write_dem(tmp, d / "dem_terraced.tif")
        tmp.unlink()
        del zt
        info["terraces_from"] = terr.name
        info["terraced_raster_m"] = r1
    elif terr is not None:
        _write_dem(terr / "terraces_dem.tif", d / "dem_terraced.tif")
        info["terraces_from"] = terr.name
    else:
        shutil.copy(d / "dem_measured.tif", d / "dem_terraced.tif")
        info["notes"].append("Step 7 has not run: the terraced layers repeat the measured DEM.")

    # ---- contours
    iv, ie = float(qc["contour_interval_m"]), int(qc["index_every"])
    lay = {}
    for name, src, simp, minlen, up in (("terraced_1m", d / "dem_terraced.tif", 0.3, 4.0, 1),
                                        ("measured_1m", d / "dem_measured.tif", 0.5, 10.0, 6)):
        if name == "terraced_1m" and tin is not None:
            import vectormesh as VM
            cl = VM.tin_contours(tin, iv, simplify_m=0.1, min_len_m=2.0, log=log)   # sliced from the vector model
            lay[name] = {"geom_type": "LineString", "fields": {"elev": "REAL", "idx": "INTEGER"}, "description": name,
                         "rows": [(g, {"elev": lev, "idx": int(abs(lev / iv) % ie == 0)})
                                  for lev, gs in cl.items() for g in gs]}
            info["layers"][name] = len(lay[name]["rows"])
            continue
        with rasterio.open(src) as s:
            z = s.read(1).astype("float64")
            tf = s.transform
        if up > 1:      # 30 m DEM: contour a bilinear 5 m resampling for smooth lines
            from rasterio.enums import Resampling
            from rasterio.warp import reproject
            from rasterio.transform import Affine
            z2 = np.zeros((z.shape[0] * up, z.shape[1] * up))
            tf2 = tf * Affine.scale(1 / up)
            reproject(z, z2, src_transform=tf, src_crs=meta["crs"], dst_transform=tf2, dst_crs=meta["crs"],
                      resampling=Resampling.bilinear)
            z, tf = z2, tf2
        cl = G.contours(z, tf, iv, simplify_m=simp, min_len_m=minlen, log=log)
        lay[name] = {"geom_type": "LineString", "fields": {"elev": "REAL", "idx": "INTEGER"},
                     "description": name,
                     "rows": [(g, {"elev": lev, "idx": int(abs(lev / iv) % ie == 0)}) for lev, gs in cl.items() for g in gs]}
        info["layers"][name] = len(lay[name]["rows"])
    G.write_gpkg(d / "contours.gpkg", lay, epsg)

    # ---- expansion (step 09)
    exp = _latest(paths.root, "terrain/20_expansion", paths.run_id, "expansion.json")
    outl, first = [], []
    dates = []
    if exp is not None:
        ej = common.read_json(exp / "expansion.json")
        versions = [v for v in ej.get("versions", []) if (exp / f"quarry_outline_{v['wayback_date']}.geojson").exists()]
        prev = None
        for v in versions:
            dt = v["wayback_date"]
            gj = json.loads((exp / f"quarry_outline_{dt}.geojson").read_text())
            geoms = [shape(f["geometry"]) for f in gj["features"]]
            g = unary_union(geoms)
            if g.is_empty:
                continue
            g = MultiPolygon([g]) if isinstance(g, Polygon) else g
            yr = int(dt[:4]) + (int(dt[5:7]) - 1) / 12
            outl.append((g, {"date": dt, "year": round(yr, 2), "area_ha": round(g.area / 1e4, 1)}))
            new = g if prev is None else g.difference(prev)
            new = new.buffer(0)
            if not new.is_empty:
                new = MultiPolygon([new]) if isinstance(new, Polygon) else new
                if isinstance(new, MultiPolygon):
                    first.append((new, {"date": dt, "year": round(yr, 2), "area_ha": round(new.area / 1e4, 1)}))
            prev = g if prev is None else unary_union([prev, g])
            dates.append(dt)
        info["expansion_from"] = exp.name
        info["expansion_attribution"] = ej.get("attribution", "")
    else:
        info["notes"].append("Step 9 has not run: the expansion layers are empty.")
    G.write_gpkg(d / "expansion.gpkg", {
        "outlines": {"geom_type": "MultiPolygon", "fields": {"date": "TEXT", "year": "REAL", "area_ha": "REAL"},
                     "rows": outl, "description": "Quarry area on each distinct archived photo"},
        "first_seen": {"geom_type": "MultiPolygon", "fields": {"date": "TEXT", "year": "REAL", "area_ha": "REAL"},
                       "rows": first, "description": "Area first seen as quarry on each photo date"}}, epsg)
    info["dates"] = dates

    # ---- plan: your bench lines + the quarry area of step 07
    rows_l, rows_q = [], []
    tc = cfg.get("terraces") or {}
    if tc.get("user_lines"):
        import walls as WL
        up = Path(tc["user_lines"])
        up = up if up.is_absolute() else paths.root / up
        if up.exists():
            for i, a in enumerate(WL.read_user_lines(up, (meta["origin_x"], meta["origin_y"]), log=log)):
                if len(a) >= 2:
                    rows_l.append((LineString(a), {"line": i}))
    if terr is not None and (terr / "pit_outline.geojson").exists():
        gj = json.loads((terr / "pit_outline.geojson").read_text())
        g = unary_union([shape(f["geometry"]) for f in gj["features"]])
        if not g.is_empty:
            rows_q.append((MultiPolygon([g]) if isinstance(g, Polygon) else g, {"source": "step 07"}))
    G.write_gpkg(d / "plan.gpkg", {
        "bench_lines": {"geom_type": "LineString", "fields": {"line": "INTEGER"}, "rows": rows_l},
        "quarry_area": {"geom_type": "MultiPolygon", "fields": {"source": "TEXT"}, "rows": rows_q}}, epsg)
    info["layers"]["bench_lines"] = len(rows_l)

    # ---- OpenStreetMap
    import osm
    kinds = {"roads": "LineString", "railways": "LineString", "waterways": "LineString",
             "buildings": "MultiPolygon", "water": "MultiPolygon", "landuse": "MultiPolygon", "places": "Point"}
    ol = {k: [] for k in kinds}
    if qc["osm"]:
        try:
            e = meta["extent"]
            from pyproj import Transformer
            t = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
            xs, ys = t.transform([e["xmin"], e["xmax"], e["xmin"], e["xmax"]], [e["ymin"], e["ymin"], e["ymax"], e["ymax"]])
            xml = osm.download((min(xs), min(ys), max(xs), max(ys)), paths.raw / "osm", log=log)
            ol = osm.parse(xml, meta["crs"])
            info["osm"] = {k: len(v) for k, v in ol.items()}
        except Exception as ex:  # noqa: BLE001 - OSM is optional
            info["notes"].append(f"OpenStreetMap data could not be downloaded ({type(ex).__name__}); the OSM "
                                 "layers are empty. The online OSM basemap layer still works.")
            log.warning("OSM download failed: %s", ex)
    G.write_gpkg(d / "osm.gpkg", {k: {"geom_type": kinds[k],
                                      "fields": {"osm_id": "TEXT", "name": "TEXT", "class": "TEXT", "tags": "TEXT"},
                                      "rows": ol.get(k, [])} for k in kinds}, epsg)
    return info


def preview(out, meta, info, png, max_px=2400):
    """Check image without QGIS: hillshade of the terraced model multiplied over the
    site photo, 5 m index contours, and the quarry outline of each photo date."""
    import sqlite3

    import numpy as np
    import rasterio
    import shapely
    from PIL import Image, ImageDraw
    from rasterio.enums import Resampling

    import gis_io as G
    import qgis_project as QP
    d = out / "data"
    e = meta["extent"]
    W_m, H_m = e["xmax"] - e["xmin"], e["ymax"] - e["ymin"]
    k = max_px / max(W_m, H_m)
    W, H = int(W_m * k), int(H_m * k)
    with rasterio.open(d / "dem_terraced.tif") as s_:
        z = s_.read(1, out_shape=(H, W), resampling=Resampling.average).astype(float)
    hs = G.hillshade(z, 1 / k).astype(float) / 255.0
    with rasterio.open(d / "satellite_site.tif") as s_:
        rgb = s_.read([1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average).transpose(1, 2, 0).astype(float)
    img = Image.fromarray(np.clip(rgb * (0.35 + 0.65 * hs[..., None]), 0, 255).astype("uint8"))
    dr = ImageDraw.Draw(img)

    def px(g):
        c = np.asarray(g.coords)
        return [((x - e["xmin"]) * k, (e["ymax"] - y) * k) for x, y in c]

    def rows(gpkg, layer, where=""):
        con = sqlite3.connect(str(gpkg))
        try:
            for blob, *a in con.execute(f'SELECT geom, * FROM "{layer}" {where}'):
                n = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]   # GeoPackage header + envelope
                yield shapely.from_wkb(bytes(blob[n:])), a
        finally:
            con.close()
    for g, _ in rows(d / "contours.gpkg", "terraced_1m", "WHERE idx = 1"):
        dr.line(px(g), fill=(125, 72, 32), width=1)
    dates = info.get("dates") or []
    cols = QP._ramp(len(dates))
    for g, a in rows(d / "expansion.gpkg", "outlines"):
        dt = next((v for v in a if isinstance(v, str) and v in dates), None)
        col = cols[dates.index(dt)] if dt else (255, 0, 0)
        for poly in getattr(g, "geoms", [g]):
            dr.line(px(poly.exterior), fill=col, width=2)
    for i, dt in enumerate(dates):
        dr.rectangle([12, 12 + 18 * i, 30, 26 + 18 * i], outline=cols[i], width=3)
        dr.text((38, 12 + 18 * i), dt, fill=(255, 255, 255))
    img.save(png)
    return png


def main(argv=None) -> int:
    import qgis_project as QP

    args, cfg, paths, log = common.stage_context(__doc__, "10", argv)
    qc = dict(DEFAULTS)
    qc.update(cfg.get("qgis") or {})
    if not args.force and common.stage_up_to_date(paths, cfg, "10"):
        log.info("Stage 10 up to date - skipping.")
        return 0
    if not qc["enabled"]:
        common.finish_stage(paths, cfg, "10", ["QGIS project disabled (qgis.enabled: false)."], [], [], log)
        return 0
    meta = common.read_json(paths.base / "meta.json")
    out = paths.root / "exchange" / "qgis" / paths.run_id
    if out.exists():
        shutil.rmtree(out)          # exchange files are rebuilt; the base terrain is not touched
    out.mkdir(parents=True)
    info = prepare_data(paths, cfg, qc, out, meta, log)
    qgz, lay = QP.write_project(TEMPLATE, out, meta, info, qc, log=log)
    checks = paths.checks
    checks.mkdir(parents=True, exist_ok=True)
    png = preview(out, meta, info, checks / "10_qgis_preview.png")
    readme = out / "README_qgis.md"
    readme.write_text(QP.readme(meta, info, lay), encoding="utf-8")
    summary = [f"QGIS project: {common.rel(paths, qgz)}",
               f"Layout {lay['paper']} at 1:{lay['scale']:,}, grid every {lay['grid_m']:,} m",
               f"Contours every {qc['contour_interval_m']:g} m: {info['layers'].get('terraced_1m', 0)} lines "
               f"(terraced model), {info['layers'].get('measured_1m', 0)} (measured DEM)",
               f"Expansion dates: {', '.join(info.get('dates', [])) or 'none'}",
               "OpenStreetMap features: " + (", ".join(f"{k} {v}" for k, v in info.get("osm", {}).items() if v) or "none")]
    summary += info["notes"]
    common.finish_stage(paths, cfg, "10", summary, [qgz, readme], [png], log, extra={"qgis": info})
    return 0


if __name__ == "__main__":
    common.run_main(main, "10")
