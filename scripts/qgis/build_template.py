"""Developer tool: builds scripts/qgis/quarry_site_template.qgs in real QGIS.

Run with QGIS's Python (3.34 or newer), on a data folder made by stage 10
(exchange/qgis/vNNN/), e.g.
    QT_QPA_PLATFORM=offscreen python3 build_template.py exchange/qgis/v003 scripts/qgis/quarry_site_template.qgs

The pipeline (stage 10, qgis_project.py) only fills this template in: CRS,
extents, layout scale and grid, expansion dates and texts. Tokens in label
texts: {{TITLE}}, {{SUBTITLE}}, {{NOTES}}, {{SOURCES}}.
"""
import sys
from pathlib import Path

from qgis.core import (QgsApplication, QgsCategorizedSymbolRenderer, QgsCoordinateReferenceSystem,
                       QgsFillSymbol, QgsHillshadeRenderer, QgsLayoutItemLabel, QgsLayoutItemLegend,
                       QgsLayoutItemMap, QgsLayoutItemMapGrid, QgsLayoutItemPage, QgsLayoutItemPicture,
                       QgsLayoutItemScaleBar, QgsLayoutMeasurement, QgsLayoutPoint, QgsLayoutSize,
                       QgsLegendStyle, QgsLineSymbol, QgsMarkerSymbol, QgsPalLayerSettings, QgsPrintLayout,
                       QgsProject, QgsRasterLayer, QgsRectangle, QgsRendererCategory, QgsRuleBasedLabeling,
                       QgsRuleBasedRenderer, QgsSingleSymbolRenderer, QgsTextBufferSettings, QgsTextFormat,
                       QgsUnitTypes, QgsVectorLayer, QgsVectorLayerSimpleLabeling, QgsColorRampShader,
                       QgsRasterShader, QgsSingleBandPseudoColorRenderer, QgsStyle,
                       QgsSimpleLineSymbolLayer, Qgis,
                       QgsRasterDataProvider)
from qgis.PyQt.QtGui import QColor, QFont, QPainter

BROWN = "125,72,32"


def text_format(size, bold=False, buffer=True, color="40,40,40"):
    tf = QgsTextFormat()
    f = QFont("Arial")
    f.setBold(bold)
    tf.setFont(f)
    tf.setSize(size)
    tf.setColor(QColor(*[int(v) for v in color.split(",")]))
    if buffer:
        b = QgsTextBufferSettings()
        b.setEnabled(True)
        b.setSize(0.8)
        b.setColor(QColor(255, 255, 255, 220))
        tf.setBuffer(b)
    return tf


def main(folder, out_path):
    folder = Path(folder).resolve()
    app = QgsApplication([], False)
    app.initQgis()
    p = QgsProject.instance()
    p.setCrs(QgsCoordinateReferenceSystem("EPSG:32635"))
    p.setTitle("{{TITLE}}")
    p.writeEntry("Paths", "/Absolute", False)
    d = folder / "data"
    root = p.layerTreeRoot()

    def add(layer, group, visible=True):
        assert layer.isValid(), layer.name()
        p.addMapLayer(layer, False)
        node = group.addLayer(layer)
        node.setItemVisibilityChecked(visible)
        node.setExpanded(False)
        return layer

    g_model = root.addGroup("Quarry Maker model")
    g_osm = root.addGroup("OpenStreetMap")
    g_relief = root.addGroup("Relief (from the terraced model)")
    g_sat = root.addGroup("Satellite")

    # ---- your bench lines, quarry area
    bl = QgsVectorLayer(f"{d}/plan.gpkg|layername=bench_lines", "Your bench lines", "ogr")
    bl.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({"color": "220,30,30", "width": "0.25"})))
    add(bl, g_model, False)
    qa = QgsVectorLayer(f"{d}/plan.gpkg|layername=quarry_area", "Quarry area (step 7)", "ogr")
    qa.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,140,0", "outline_width": "0.5", "outline_style": "dash"})))
    add(qa, g_model, False)

    # ---- contours from the terraced model (index every 5 m labelled), measured (hidden)
    def contour_layer(name, title, color, visible):
        v = QgsVectorLayer(f"{d}/contours.gpkg|layername={name}", title, "ogr")
        r = QgsRuleBasedRenderer.Rule(None)
        r.appendChild(QgsRuleBasedRenderer.Rule(QgsLineSymbol.createSimple({"color": color, "width": "0.25"}),
                                                filterExp='"idx" = 1', label="Index contour (every 5 m)"))
        r.appendChild(QgsRuleBasedRenderer.Rule(QgsLineSymbol.createSimple({"color": color + ",130", "width": "0.08"}),
                                                filterExp='"idx" = 0', label="Contour (every 1 m)"))
        v.setRenderer(QgsRuleBasedRenderer(r))
        ls = QgsPalLayerSettings()
        ls.fieldName = 'format_number("elev", 0)'
        ls.isExpression = True
        ls.placement = QgsPalLayerSettings.Curved
        ls.repeatDistance = 250
        ls.minFeatureSize = 40
        ls.repeatDistanceUnit = QgsUnitTypes.RenderMillimeters
        ls.setFormat(text_format(5.5, color="125,72,32"))
        lr = QgsRuleBasedLabeling.Rule(ls)
        lr.setFilterExpression('"idx" = 1 AND round("elev") % 10 = 0')     # labels every 10 m
        lroot = QgsRuleBasedLabeling.Rule(None)
        lroot.appendChild(lr)
        v.setLabeling(QgsRuleBasedLabeling(lroot))
        v.setLabelsEnabled(True)
        return add(v, g_model, visible)
    contour_layer("terraced_1m", "Contours 1 m - terraced model", BROWN, True)
    contour_layer("measured_1m", "Contours 1 m - measured DEM (30 m)", "60,90,140", False)

    # ---- expansion (categories are rewritten by the pipeline for each run's dates)
    def exp_layer(name, title, filled, visible):
        v = QgsVectorLayer(f"{d}/expansion.gpkg|layername={name}", title, "ogr")
        cats = []
        dates = sorted({f["date"] for f in v.getFeatures()}) or ["2020-01-01"]
        for i, dt in enumerate(dates):
            if filled:
                s = QgsFillSymbol.createSimple({"color": "200,0,0,150", "outline_style": "no"})
            else:
                s = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "200,0,0", "outline_width": "0.45"})
            cats.append(QgsRendererCategory(dt, s, dt))
        v.setRenderer(QgsCategorizedSymbolRenderer("date", cats))
        return add(v, g_model, visible)
    exp_layer("outlines", "Quarry outline by photo date", False, True)
    exp_layer("first_seen", "Quarry growth (first seen)", True, False)

    # ---- OSM
    pl = QgsVectorLayer(f"{d}/osm.gpkg|layername=places", "Places", "ogr")
    pl.setRenderer(QgsSingleSymbolRenderer(QgsMarkerSymbol.createSimple({"name": "circle", "size": "1.2",
                                                                         "color": "40,40,40"})))
    ls = QgsPalLayerSettings()
    ls.fieldName = "name"
    ls.setFormat(text_format(8, bold=True))
    pl.setLabeling(QgsVectorLayerSimpleLabeling(ls))
    pl.setLabelsEnabled(True)
    add(pl, g_osm)
    rd = QgsVectorLayer(f"{d}/osm.gpkg|layername=roads", "Roads", "ogr")
    sym = QgsLineSymbol.createSimple({"color": "90,90,90", "width": "0.7"})
    sym.appendSymbolLayer(QgsSimpleLineSymbolLayer(QColor(255, 250, 235), 0.45))
    rd.setRenderer(QgsSingleSymbolRenderer(sym))
    add(rd, g_osm)
    for name, title, s in (("railways", "Railways", QgsLineSymbol.createSimple({"color": "60,60,60", "width": "0.5",
                                                                                 "line_style": "dash"})),
                           ("waterways", "Streams", QgsLineSymbol.createSimple({"color": "60,130,200", "width": "0.4"})),
                           ("buildings", "Buildings", QgsFillSymbol.createSimple({"color": "215,205,195",
                                                                                  "outline_color": "120,110,100",
                                                                                  "outline_width": "0.12"})),
                           ("water", "Water", QgsFillSymbol.createSimple({"color": "150,195,230", "outline_style": "no"})),
                           ("landuse", "Land use", QgsFillSymbol.createSimple({"color": "180,210,150,90",
                                                                               "outline_color": "120,160,90",
                                                                               "outline_width": "0.1"}))):
        v = QgsVectorLayer(f"{d}/osm.gpkg|layername={name}", title, "ogr")
        v.setRenderer(QgsSingleSymbolRenderer(s))
        add(v, g_osm, name not in ("landuse",))

    # ---- relief from the terraced model (hillshade multiplied over the photo), measured hidden
    def hs_layer(fn, title, visible, opacity):
        r = QgsRasterLayer(f"{d}/{fn}", title)
        h = QgsHillshadeRenderer(r.dataProvider(), 1, 315, 45)
        h.setZFactor(1.0)
        h.setMultiDirectional(True)
        h.setOpacity(opacity)
        r.setRenderer(h)
        r.setBlendMode(QPainter.CompositionMode_Multiply)
        # resample the elevations smoothly BEFORE shading (else nearest-neighbour rows give stripes)
        r.setResamplingStage(Qgis.RasterResamplingStage.Provider)
        r.dataProvider().setZoomedInResamplingMethod(QgsRasterDataProvider.ResamplingMethod.Bilinear)
        r.dataProvider().setZoomedOutResamplingMethod(QgsRasterDataProvider.ResamplingMethod.Bilinear)
        return add(r, g_relief, visible)
    hs_layer("dem_terraced.tif", "Hillshade - terraced model", True, 0.75)
    hs_layer("dem_measured.tif", "Hillshade - measured DEM (30 m)", False, 0.75)
    el = QgsRasterLayer(f"{d}/dem_terraced.tif", "Elevation colours - terraced model")
    st = el.dataProvider().bandStatistics(1)
    ramp = QgsStyle.defaultStyle().colorRamp("Spectral")
    ramp.invert()
    sh = QgsColorRampShader(st.minimumValue, st.maximumValue, ramp)
    sh.classifyColorRamp(9)
    rs = QgsRasterShader()
    rs.setRasterShaderFunction(sh)
    ren = QgsSingleBandPseudoColorRenderer(el.dataProvider(), 1, rs)
    ren.setOpacity(0.55)
    el.setRenderer(ren)
    add(el, g_relief, False)

    # ---- satellite
    add(QgsRasterLayer(f"{d}/satellite_detail.tif", "Satellite - quarry, hi-res (zoom 18)"), g_sat)
    add(QgsRasterLayer(f"{d}/satellite_site.tif", "Satellite - whole site (zoom 17)"), g_sat)
    esri = QgsRasterLayer("type=xyz&url=https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/"
                          "tile/%7Bz%7D/%7By%7D/%7Bx%7D&zmax=19&zmin=0", "Esri World Imagery (online)", "wms")
    add(esri, g_sat, False)
    osmt = QgsRasterLayer("type=xyz&url=https://tile.openstreetmap.org/%7Bz%7D/%7Bx%7D/%7By%7D.png&zmax=19&zmin=0",
                          "OpenStreetMap (online)", "wms")
    add(osmt, g_sat, False)

    # ---- A1 layout
    lay = QgsPrintLayout(p)
    lay.initializeDefaults()
    lay.setName("Site plan A1")
    lay.pageCollection().page(0).setPageSize("A1", QgsLayoutItemPage.Landscape)
    m = QgsLayoutItemMap(lay)
    m.setId("Main map")
    lay.addLayoutItem(m)
    m.attemptMove(QgsLayoutPoint(25, 20))
    m.attemptResize(QgsLayoutSize(620, 554))
    m.setExtent(QgsRectangle(702690, 4189950, 710490, 4196850))
    m.setScale(15000)
    m.setFrameEnabled(True)
    m.setFrameStrokeWidth(QgsLayoutMeasurement(0.3))
    g = QgsLayoutItemMapGrid("UTM grid", m)
    g.setIntervalX(500)
    g.setIntervalY(500)
    g.setStyle(QgsLayoutItemMapGrid.Cross)
    g.setCrossLength(2.5)
    g.setGridLineColor(QColor(255, 255, 255, 230))
    g.setGridLineWidth(0.2)
    g.setFrameStyle(QgsLayoutItemMapGrid.Zebra)
    g.setFrameWidth(2.0)
    g.setFramePenSize(0.2)
    g.setAnnotationEnabled(True)
    g.setAnnotationPrecision(0)
    g.setAnnotationFormat(QgsLayoutItemMapGrid.Decimal)
    for side in (QgsLayoutItemMapGrid.Left, QgsLayoutItemMapGrid.Right):
        g.setAnnotationDirection(QgsLayoutItemMapGrid.Vertical, side)
    for side in (QgsLayoutItemMapGrid.Left, QgsLayoutItemMapGrid.Right, QgsLayoutItemMapGrid.Top,
                 QgsLayoutItemMapGrid.Bottom):
        g.setAnnotationPosition(QgsLayoutItemMapGrid.OutsideMapFrame, side)
    g.setAnnotationFrameDistance(1.5)
    g.setAnnotationTextFormat(text_format(7, buffer=False))
    m.grids().addGrid(g)
    t = QgsLayoutItemMapGrid("100 m ticks", m)
    t.setIntervalX(100)
    t.setIntervalY(100)
    t.setStyle(QgsLayoutItemMapGrid.FrameAnnotationsOnly)
    t.setFrameStyle(QgsLayoutItemMapGrid.InteriorTicks)
    t.setFrameWidth(1.2)
    t.setFramePenSize(0.2)
    t.setAnnotationEnabled(False)
    m.grids().addGrid(t)

    x0 = 668
    title = QgsLayoutItemLabel(lay)
    title.setId("Title")
    title.setText("{{TITLE}}")
    title.setTextFormat(text_format(20, bold=True, buffer=False))
    lay.addLayoutItem(title)
    title.attemptMove(QgsLayoutPoint(x0, 20))
    title.attemptResize(QgsLayoutSize(155, 22))
    sub = QgsLayoutItemLabel(lay)
    sub.setId("Subtitle")
    sub.setText("{{SUBTITLE}}")
    sub.setTextFormat(text_format(9, buffer=False))
    lay.addLayoutItem(sub)
    sub.attemptMove(QgsLayoutPoint(x0, 43))
    sub.attemptResize(QgsLayoutSize(155, 22))

    na = QgsLayoutItemPicture(lay)
    na.setId("North arrow")
    na.setPicturePath(":/images/north_arrows/layout_default_north_arrow.svg")
    na.setLinkedMap(m)
    na.setNorthMode(QgsLayoutItemPicture.GridNorth)
    lay.addLayoutItem(na)
    na.attemptMove(QgsLayoutPoint(x0, 72))
    na.attemptResize(QgsLayoutSize(22, 30))

    sb = QgsLayoutItemScaleBar(lay)
    sb.setId("Scale bar")
    sb.setLinkedMap(m)
    sb.applyDefaultSettings()
    sb.setStyle("Single Box")
    sb.setUnits(QgsUnitTypes.DistanceMeters)
    sb.setUnitLabel("m")
    sb.setNumberOfSegmentsLeft(1)
    sb.setNumberOfSegments(4)
    sb.setUnitsPerSegment(250)
    sb.setSegmentSizeMode(0)
    sb.setHeight(3)
    sb.setTextFormat(text_format(8, buffer=False))
    lay.addLayoutItem(sb)
    sb.attemptMove(QgsLayoutPoint(x0 + 30, 80))
    scl = QgsLayoutItemLabel(lay)
    scl.setId("Scale text")
    scl.setText("Scale 1:[% format_number(map_get(item_variables('Main map'), 'map_scale'), 0) %] (on A1)")
    scl.setTextFormat(text_format(9, buffer=False))
    lay.addLayoutItem(scl)
    scl.attemptMove(QgsLayoutPoint(x0 + 30, 94))
    scl.attemptResize(QgsLayoutSize(120, 8))

    lg = QgsLayoutItemLegend(lay)
    lg.setId("Legend")
    lg.setTitle("Legend")
    lg.setLinkedMap(m)
    lg.setLegendFilterByMapEnabled(True)
    lg.setAutoUpdateModel(False)
    lay.addLayoutItem(lg)
    keep = {"Contours 1 m - terraced model", "Quarry outline by photo date", "Your bench lines", "Roads",
            "Buildings", "Water", "Streams", "Quarry area (step 7)"}
    lroot = lg.model().rootGroup()
    for node in list(lroot.findLayers()):
        if node.layer().name() not in keep:
            node.parent().removeChildNode(node)
    for grp in list(lroot.children()):
        if not grp.children():
            lroot.removeChildNode(grp)
    lg.setStyleFont(QgsLegendStyle.Title, QFont("Arial", 12, QFont.Bold))
    lg.setStyleFont(QgsLegendStyle.Group, QFont("Arial", 9, QFont.Bold))
    lg.setStyleFont(QgsLegendStyle.Subgroup, QFont("Arial", 8, QFont.Bold))
    lg.setStyleFont(QgsLegendStyle.SymbolLabel, QFont("Arial", 8))
    lg.attemptMove(QgsLayoutPoint(x0, 110))
    lg.setResizeToContents(True)

    notes = QgsLayoutItemLabel(lay)
    notes.setId("Notes")
    notes.setText("{{NOTES}}")
    notes.setTextFormat(text_format(7, buffer=False))
    lay.addLayoutItem(notes)
    notes.attemptMove(QgsLayoutPoint(x0, 420))
    notes.attemptResize(QgsLayoutSize(155, 100))
    src = QgsLayoutItemLabel(lay)
    src.setId("Sources")
    src.setText("{{SOURCES}}")
    src.setTextFormat(text_format(6, buffer=False, color="90,90,90"))
    lay.addLayoutItem(src)
    src.attemptMove(QgsLayoutPoint(x0, 522))
    src.attemptResize(QgsLayoutSize(155, 52))
    p.layoutManager().addLayout(lay)

    p.write(str(out_path))
    print("template written:", out_path)
    app.exitQgis()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
