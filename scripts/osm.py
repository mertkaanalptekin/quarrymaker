"""OpenStreetMap data for the site (© OpenStreetMap contributors, ODbL 1.0).

Downloads OSM XML for a WGS84 bbox from an Overpass server, or, when none
answers, from the OSM editing API in small tiles (its limits: 0.25 deg² and
50,000 nodes per request; fine for a site). Both return the same OSM XML.
Raw responses are cached. Ways become lines or polygons; simple multipolygon
relations (outer/inner rings) become polygons.
"""
from __future__ import annotations

import hashlib
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ATTRIBUTION = "© OpenStreetMap contributors (ODbL 1.0, openstreetmap.org/copyright)"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
OSM_API = "https://api.openstreetmap.org/api/0.6/map"
UA = "QuarryMaker/1.0 (research terrain pipeline)"

# layer name -> (tag test, geometry kind)
LAYERS = {
    "roads": "line", "railways": "line", "waterways": "line",
    "buildings": "polygon", "water": "polygon", "landuse": "polygon",
    "places": "point",
}


def _classify(tags, closed):
    if "building" in tags and closed:
        return "buildings"
    if "highway" in tags and not (closed and tags.get("area") == "yes"):
        return "roads"
    if "railway" in tags and not closed:
        return "railways"
    if "waterway" in tags and not closed:
        return "waterways"
    if closed and (tags.get("natural") == "water" or "water" in tags or tags.get("landuse") in ("reservoir", "basin")):
        return "water"
    if closed and ("landuse" in tags or tags.get("natural") in ("scrub", "wood", "grassland", "bare_rock",
                                                                 "heath", "scree")
                   or tags.get("leisure") in ("park", "pitch")):
        return "landuse"
    return None


def _get(url, params=None, data=None, timeout=120):
    import requests
    h = {"User-Agent": UA}
    if data is not None:
        r = requests.post(url, data=data, headers=h, timeout=timeout)
    else:
        r = requests.get(url, params=params, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.content


def download(bbox, cache_dir, log=None, throttle_s=1.0):
    """bbox = (west, south, east, north) WGS84. Returns a list of OSM XML byte strings."""
    w, s, e, n = bbox
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{w:.5f},{s:.5f},{e:.5f},{n:.5f}".encode()).hexdigest()[:10]
    cached = sorted(cache_dir.glob(f"osm_{key}_*.osm"))
    if cached:
        if log:
            log.info("OSM data from cache (%d file(s))", len(cached))
        return [p.read_bytes() for p in cached]
    q = (f"[out:xml][timeout:120];(nwr({s},{w},{n},{e}););(._;>;);out body qt;")
    for url in OVERPASS:
        try:
            b = _get(url, data={"data": q}, timeout=180)
            if b.lstrip().startswith(b"<?xml") and b"<osm" in b[:500]:
                (cache_dir / f"osm_{key}_overpass.osm").write_bytes(b)
                if log:
                    log.info("OSM data from %s (%.1f MB)", url.split("/")[2], len(b) / 1e6)
                return [b]
        except Exception as ex:  # noqa: BLE001 - try the next source
            if log:
                log.info("Overpass %s not available (%s)", url.split("/")[2], type(ex).__name__)
    # OSM API in tiles of at most 0.02 deg
    import numpy as np
    xs = np.linspace(w, e, int(np.ceil((e - w) / 0.02)) + 1)
    ys = np.linspace(s, n, int(np.ceil((n - s) / 0.02)) + 1)
    out = []
    k = 0
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            bb = f"{xs[i]:.6f},{ys[j]:.6f},{xs[i + 1]:.6f},{ys[j + 1]:.6f}"
            b = None
            for t in range(3):
                try:
                    b = _get(OSM_API, params={"bbox": bb})
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(3 * (t + 1))
            if b is None:
                raise RuntimeError(f"OpenStreetMap download failed for tile {bb}")
            p = cache_dir / f"osm_{key}_api{k:03d}.osm"
            p.write_bytes(b)
            out.append(b)
            k += 1
            time.sleep(throttle_s)
    if log:
        log.info("OSM data from the OSM API in %d tiles (%.1f MB)", k, sum(len(b) for b in out) / 1e6)
    return out


def parse(xml_list, to_crs):
    """OSM XML -> {layer: [(shapely geometry in to_crs, attrs)]}. to_crs: EPSG code or CRS string."""
    from pyproj import Transformer
    from shapely.geometry import LineString, MultiPolygon, Point, Polygon
    from shapely.ops import linemerge, polygonize, unary_union

    tr = Transformer.from_crs("EPSG:4326", to_crs, always_xy=True)
    nodes, ways, rels, ntags = {}, {}, {}, {}
    for b in xml_list:
        root = ET.fromstring(b)
        for el in root:
            if el.tag == "node":
                i = int(el.get("id"))
                nodes[i] = (float(el.get("lon")), float(el.get("lat")))
                t = {c.get("k"): c.get("v") for c in el if c.tag == "tag"}
                if t:
                    ntags[i] = t
            elif el.tag == "way":
                ways[int(el.get("id"))] = ([int(c.get("ref")) for c in el if c.tag == "nd"],
                                           {c.get("k"): c.get("v") for c in el if c.tag == "tag"})
            elif el.tag == "relation":
                rels[int(el.get("id"))] = ([(c.get("type"), int(c.get("ref")), c.get("role")) for c in el
                                            if c.tag == "member"],
                                           {c.get("k"): c.get("v") for c in el if c.tag == "tag"})

    def xy(refs):
        pts = [nodes[r] for r in refs if r in nodes]
        if not pts:
            return None
        x, y = tr.transform([p[0] for p in pts], [p[1] for p in pts])
        return list(zip(x, y))

    def attrs(tags, kind):
        return {"osm_id": kind, "name": tags.get("name", tags.get("name:tr", "")),
                "class": next((f"{k}={tags[k]}" for k in ("highway", "railway", "waterway", "building", "landuse",
                                                          "natural", "water", "leisure", "place") if k in tags), ""),
                "tags": ";".join(f"{k}={v}" for k, v in sorted(tags.items()) if not k.startswith("source"))[:1000]}
    out = {k: [] for k in LAYERS}
    rel_ways = set()
    for rid, (mem, tags) in rels.items():
        if tags.get("type") != "multipolygon":
            continue
        lay = _classify(tags, True)
        if lay not in ("buildings", "water", "landuse"):
            continue
        outer, inner = [], []
        for typ, ref, role in mem:
            if typ == "way" and ref in ways:
                c = xy(ways[ref][0])
                if c and len(c) >= 2:
                    (inner if role == "inner" else outer).append(LineString(c))
                    rel_ways.add(ref)
        try:
            po = list(polygonize(linemerge(outer))) if outer else []
            pi = list(polygonize(linemerge(inner))) if inner else []
            if po:
                g = unary_union(po)
                if pi:
                    g = g.difference(unary_union(pi))
                if not g.is_empty:
                    out[lay].append((g if isinstance(g, MultiPolygon) else MultiPolygon([g]) if isinstance(g, Polygon)
                                     else g, attrs(tags, f"relation/{rid}")))
        except Exception:  # noqa: BLE001 - skip broken relations
            pass
    for wid, (refs, tags) in ways.items():
        if not tags:
            continue
        closed = len(refs) > 3 and refs[0] == refs[-1]
        lay = _classify(tags, closed)
        if lay is None or (wid in rel_ways and lay in ("water", "landuse")):
            continue
        c = xy(refs)
        if not c or len(c) < 2:
            continue
        if LAYERS[lay] == "polygon":
            if len(c) < 4:
                continue
            g = Polygon(c)
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_empty:
                continue
            g = MultiPolygon([g]) if isinstance(g, Polygon) else g
        else:
            g = LineString(c)
        out[lay].append((g, attrs(tags, f"way/{wid}")))
    for nid, tags in ntags.items():
        if "place" in tags and "name" in tags:
            x, y = tr.transform(*nodes[nid])
            a = attrs(tags, f"node/{nid}")
            a["class"] = tags["place"]
            out["places"].append((Point(x, y), a))
    # remove duplicates from overlapping API tiles (same osm_id)
    for k, v in out.items():
        seen, keep = set(), []
        for g, a in v:
            if a["osm_id"] not in seen:
                seen.add(a["osm_id"])
                keep.append((g, a))
        out[k] = keep
    return out
