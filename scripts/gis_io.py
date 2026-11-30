"""Small GIS helpers with no GDAL command-line dependency.

* contours(z, transform, interval): marching squares on a north-up grid,
  returns {level: [shapely LineString, ...]} in CRS coordinates.
* write_gpkg(path, layers, epsg): a minimal, valid OGC GeoPackage (SQLite +
  standard WKB geometry blobs + R-tree spatial index) that QGIS reads natively.
* hillshade(z, res, azimuth, altitude): 0..255 shaded relief.
"""
from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- contours
def contours(z, transform, interval=1.0, base=0.0, simplify_m=0.0, min_len_m=0.0, log=None):
    """Contour lines of z (2-D, north-up grid, cell centres at transform * (c+0.5, r+0.5)).
    Levels are base + k * interval. Returns {level: [LineString, ...]}."""
    import shapely
    from shapely.geometry import LineString

    z = np.asarray(z, dtype="float64")
    Hh, Ww = z.shape
    a, c0, e, f0 = transform.a, transform.c, transform.e, transform.f
    xs = c0 + (np.arange(Ww) + 0.5) * a
    ys = f0 + (np.arange(Hh) + 0.5) * e
    v00, v01, v10, v11 = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]   # TL, TR, BL, BR of each cell
    cmin = np.minimum(np.minimum(v00, v01), np.minimum(v10, v11))
    cmax = np.maximum(np.maximum(v00, v01), np.maximum(v10, v11))
    ok = np.isfinite(cmin) & np.isfinite(cmax)
    lo = np.ceil((np.nanmin(z) - base) / interval) * interval + base
    hi = np.floor((np.nanmax(z) - base) / interval) * interval + base
    levels = np.arange(lo, hi + interval / 2, interval)
    # a cell is crossed by level L when cmin <= L < cmax; sort cells by cmin for fast lookup
    cid = np.nonzero(ok.ravel() & (cmax.ravel() > cmin.ravel()))[0]
    order = np.argsort(cmin.ravel()[cid], kind="stable")
    cid = cid[order]
    cmin_s = cmin.ravel()[cid]
    cmax_s = cmax.ravel()[cid]
    out = {}
    W1 = Ww - 1
    for L in levels:
        nend = np.searchsorted(cmin_s, L, side="right")
        sel = cid[:nend][cmax_s[:nend] > L]
        if len(sel) == 0:
            continue
        r = sel // W1
        cc = sel % W1
        t00, t01, t10, t11 = z[r, cc], z[r, cc + 1], z[r + 1, cc], z[r + 1, cc + 1]
        b = ((t00 > L).astype(np.int8) | ((t01 > L).astype(np.int8) << 1)
             | ((t11 > L).astype(np.int8) << 2) | ((t10 > L).astype(np.int8) << 3))

        # crossing points on the 4 edges; identical formulas on shared edges give identical floats
        def hx(rr, c1, za, zb):        # horizontal edge between (rr, c1) and (rr, c1+1)
            t = (L - za) / (zb - za)
            return np.c_[xs[c1] + t * a, np.full(len(t), 0.0) + ys[rr]]

        def vy(r1, cc_, za, zb):       # vertical edge between (r1, cc_) and (r1+1, cc_)
            t = (L - za) / (zb - za)
            return np.c_[np.full(len(t), 0.0) + xs[cc_], ys[r1] + t * e]
        with np.errstate(divide="ignore", invalid="ignore"):
            pT = hx(r, cc, t00, t01)
            pB = hx(r + 1, cc, t10, t11)
            pL = vy(r, cc, t00, t10)
            pR = vy(r, cc + 1, t01, t11)
        E = np.stack([pT, pR, pB, pL], 1)          # edges: 0 top, 1 right, 2 bottom, 3 left
        # edge pairs per case (corner bits: 1 TL, 2 TR, 4 BR, 8 BL)
        table = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 6: [(0, 2)], 7: [(3, 2)],
                 8: [(2, 3)], 9: [(2, 0)], 11: [(2, 1)], 12: [(1, 3)], 13: [(1, 0)], 14: [(0, 3)]}
        segs = []
        for case, pairs in table.items():
            m = b == case
            if m.any():
                for e1, e2 in pairs:
                    segs.append(np.stack([E[m, e1], E[m, e2]], 1))
        # saddles 5 (TL, BR above) and 10 (TR, BL above): decide by the cell centre.
        # Centre on the same side as a corner pair -> that pair is joined and the other
        # two corners are cut off.
        for case in (5, 10):
            m = b == case
            if not m.any():
                continue
            ctr_above = (t00[m] + t01[m] + t10[m] + t11[m]) / 4 > L
            Em = E[m]
            cut_tr_bl = ctr_above if case == 5 else ~ctr_above     # TR and BL corners cut off
            A1 = np.stack([Em[:, 0], Em[:, 1]], 1); A2 = np.stack([Em[:, 2], Em[:, 3]], 1)   # TR, BL
            B1 = np.stack([Em[:, 3], Em[:, 0]], 1); B2 = np.stack([Em[:, 1], Em[:, 2]], 1)   # TL, BR
            k = cut_tr_bl[:, None, None]
            segs += [np.where(k, A1, B1), np.where(k, A2, B2)]
        S = np.concatenate(segs)
        S = S[np.isfinite(S).all(axis=(1, 2))]
        if not len(S):
            continue
        merged = shapely.line_merge(shapely.multilinestrings(shapely.linestrings(S)))
        geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        lines = []
        for g in geoms:
            if simplify_m > 0:
                g = g.simplify(simplify_m)
            if g.length >= min_len_m and isinstance(g, LineString):
                lines.append(g)
        if lines:
            out[round(float(L), 3)] = lines
    if log:
        n = sum(len(v) for v in out.values())
        log.info("Contours every %g m: %d levels, %d lines", interval, len(out), n)
    return out


# --------------------------------------------------------------------------- hillshade
def hillshade(z, res, azimuth=315.0, altitude=45.0, zfactor=1.0):
    gy, gx = np.gradient(np.asarray(z, float) * zfactor, res)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, -gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(360.0 - azimuth + 90.0)
    alt = np.radians(altitude)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(hs * 255, 0, 255).astype("uint8")


# --------------------------------------------------------------------------- GeoPackage
_GEOM_TYPES = {"Point": 1, "LineString": 2, "Polygon": 3, "MultiPoint": 4, "MultiLineString": 5,
               "MultiPolygon": 6}


def _gp_blob(geom, srs_id):
    import shapely
    minx, miny, maxx, maxy = geom.bounds
    hdr = b"GP" + bytes([0, 0b00000011]) + struct.pack("<i", srs_id) + struct.pack("<4d", minx, maxx, miny, maxy)
    return hdr + shapely.to_wkb(geom, byte_order=1, output_dimension=2)


def _wkt_for(epsg):
    try:
        from pyproj import CRS
        return CRS.from_epsg(epsg).to_wkt("WKT1_GDAL")
    except Exception:
        return "undefined"


def write_gpkg(path, layers, epsg):
    """layers: {name: dict(geom_type='LineString'|'MultiPolygon'|..., fields={name: 'TEXT'|'REAL'|'INTEGER'},
    rows=[(shapely geometry, {field: value}), ...])}. Overwrites the file."""
    path = Path(path)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(str(path))
    cur = con.cursor()
    cur.execute("PRAGMA application_id = 1196444487")      # 'GPKG'
    cur.execute("PRAGMA user_version = 10200")
    cur.executescript("""
    CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
        organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL,
        description TEXT);
    CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
        identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT
        (strftime('%Y-%m-%dT%H:%M:%fZ','now')), min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
        srs_id INTEGER);
    CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
        geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
        CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));
    CREATE TABLE gpkg_extensions (table_name TEXT, column_name TEXT, extension_name TEXT NOT NULL,
        definition TEXT NOT NULL, scope TEXT NOT NULL);
    """)
    cur.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
        ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", None),
        ("Undefined geographic SRS", 0, "NONE", 0, "undefined", None),
        ("WGS 84 geodetic", 4326, "EPSG", 4326, _wkt_for(4326), None),
    ])
    if epsg != 4326:
        cur.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
                    (f"EPSG:{epsg}", epsg, "EPSG", epsg, _wkt_for(epsg), None))
    for name, spec in layers.items():
        fields = spec.get("fields", {})
        cols = "".join(f', "{k}" {t}' for k, t in fields.items())
        cur.execute(f'CREATE TABLE "{name}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB{cols})')
        rows = [(g, a) for g, a in spec["rows"] if g is not None and not g.is_empty]
        fcols = "".join(f', "{k}"' for k in fields)
        ins = f'INSERT INTO "{name}" (geom{fcols}) VALUES (?{", ?" * len(fields)})'
        cur.executemany(ins, ((_gp_blob(g, epsg), *[a.get(k) for k in fields]) for g, a in rows))
        if rows:
            b = np.array([g.bounds for g, _ in rows])
            ext = (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))
        else:
            ext = (None, None, None, None)
        cur.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y,"
                    " max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?,?)",
                    (name, "features", name, spec.get("description", ""), *ext, epsg))
        cur.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,0,0)",
                    (name, "geom", spec.get("geom_type", "GEOMETRY").upper(), epsg))
        # R-tree spatial index (gpkg_rtree_index extension)
        cur.execute(f'CREATE VIRTUAL TABLE "rtree_{name}_geom" USING rtree(id, minx, maxx, miny, maxy)')
        cur.executemany(f'INSERT INTO "rtree_{name}_geom" VALUES (?,?,?,?,?)',
                        ((i + 1, g.bounds[0], g.bounds[2], g.bounds[1], g.bounds[3]) for i, (g, _) in enumerate(rows)))
        cur.execute("INSERT INTO gpkg_extensions VALUES (?,?,?,?,?)",
                    (name, "geom", "gpkg_rtree_index", "http://www.geopackage.org/spec120/#extension_rtree",
                     "write-only"))
    con.commit()
    con.close()
    return path
